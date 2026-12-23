"""Benchmark of a tabular foundation model (TabICL) against CatBoost, on the folds of run_pipeline.py.

    python scripts/benchmark_tabular_fm.py --device cpu --folds 1      # one fold
    python scripts/benchmark_tabular_fm.py --device cpu                # 5-fold CV, about 3 min per TabICL fold
    python scripts/benchmark_tabular_fm.py --device cpu --submit       # 50/50 blend; hours of CPU for TabICL

TabICL needs `uv sync --extra tabicl`; `--models cat` runs without it.
"""

import argparse
import sys
import time
from pathlib import Path

try:
    # Must come before lightgbm / catboost: on macOS their two OpenMP runtimes deadlock otherwise
    import torch
except ImportError:
    torch = None

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import DATA_DIR, ROOT, cached_matrices
from src.models import GoalDiffFeature, make_booster, make_ranker
from src.utils import make_submission, save_experiment

N_SELECTED = 250
PREDICT_CHUNK = 2500  # rows per TabICL call: the 25k test rows at once do not fit in 18 GB
BLEND_WEIGHTS = (0.3, 0.5, 0.7)


def make_tabicl(args):
    from tabicl import TabICLClassifier

    safety = {key: {"safety_factor": args.mem_safety} for key in ("COL_CONFIG", "ROW_CONFIG", "ICL_CONFIG")}
    return TabICLClassifier(n_estimators=args.tabicl_estimators, device=args.device, batch_size=1,
                            random_state=42, inference_config=safety)


def fit_predict(X_train, y, goal_diff, X_new, args):
    """Probabilities of each model on `X_new`, from the same features ranked on the train rows."""
    step = GoalDiffFeature(pd.Series(goal_diff, index=X_train.index))
    A, B = step.fit_transform(X_train), step.transform(X_new)
    ranked = A.columns[np.argsort(make_ranker().fit(A, y).feature_importances_)[::-1]]
    probas = {}
    for name in args.models:
        start = time.time()
        # TabICL memory grows with rows x columns: it gets the head of the same ranking
        columns = sorted(ranked[:N_SELECTED if name == "cat" else args.fm_features], key=A.columns.get_loc)
        model = make_booster("cat") if name == "cat" else make_tabicl(args)
        model.fit(A[columns].to_numpy(), y)
        rows = B[columns].to_numpy()
        probas[name] = np.vstack([model.predict_proba(rows[i:i + PREDICT_CHUNK])
                                  for i in range(0, len(rows), PREDICT_CHUNK)])
        print(f"  {name}: {time.time() - start:.0f}s", flush=True)
    return probas


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=["cat", "tabicl"], default=["cat", "tabicl"])
    parser.add_argument("--device", default="cpu", help="cpu, cuda or mps (see docs/tabular_foundation_model.md)")
    parser.add_argument("--folds", type=int, default=5, help="how many of the 5 folds to run")
    parser.add_argument("--tabicl-estimators", type=int, default=8)
    parser.add_argument("--fm-features", type=int, default=100)
    parser.add_argument("--mem-safety", type=float, default=0.5, help="TabICL auto-batching safety factor")
    parser.add_argument("--submit", action="store_true", help="after the CV, submit the 50/50 blend")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    args = parser.parse_args()
    if "tabicl" in args.models and torch is None:
        sys.exit("TabICL is not installed: uv sync --extra tabicl")

    X, y, goal_diff, X_test, test_ids = cached_matrices(args.data, args.cache)
    oof = {n: np.full((len(y), 3), np.nan) for n in args.models}
    for k, (train, val) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)):
        if k == args.folds:
            break
        print(f"Fold {k + 1}/{args.folds}", flush=True)
        for n, proba in fit_predict(X.iloc[train], y[train], goal_diff[train], X.iloc[val], args).items():
            oof[n][val] = proba
    done = ~np.isnan(oof[args.models[0]][:, 0])

    scored = {n: p[done] for n, p in oof.items()}
    both = {"cat", "tabicl"} <= set(scored)
    if both:
        same = (scored["cat"].argmax(axis=1) == scored["tabicl"].argmax(axis=1)).mean()
        print(f"The two models predict the same class for {same:.1%} of the matches")
        scored |= {f"blend tabicl w={w}": w * scored["tabicl"] + (1 - w) * scored["cat"] for w in BLEND_WEIGHTS}
    results = {}
    for n, p in scored.items():
        results[n] = accuracy_score(y[done], p.argmax(axis=1))
        print(f"{n:20s} accuracy {results[n]:.4f}  log-loss {log_loss(y[done], p, labels=[0, 1, 2]):.4f}")
    if args.folds < 5:
        return

    library = args.cache / "library"
    library.mkdir(parents=True, exist_ok=True)
    submission = None
    if args.submit and both:
        test = fit_predict(X, y, goal_diff, X_test, args)
        np.save(library / "oof_tabicl.npy", oof["tabicl"])  # lets ensemble_search.py use TabICL
        np.save(library / "test_tabicl.npy", test["tabicl"])
        submission = make_submission(test_ids, (test["cat"] + test["tabicl"]) / 2)
    score = results["blend tabicl w=0.5"] if submission is not None else max(results.values())
    save_experiment(score, {"models": args.models, "results": results}, "TabICL benchmark, leak-free CV", submission)


if __name__ == "__main__":
    main()
