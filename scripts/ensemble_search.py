"""Greedy ensemble over a library of diverse models, scored with nested cross-validation.

1. Build: out-of-fold and test probabilities of each candidate, on the folds of run_pipeline.py. Everything
   fitted, PRED_GOAL_DIFF included, is refitted per fold. Saved in cache/library/ and reused.
2. Select: greedy forward selection with replacement (Caruana et al., 2004) minimising the log-loss. Weights
   are chosen on 4 folds and scored on the 5th: scoring them where they were chosen would flatter them.

    python scripts/ensemble_search.py                # build + select
    python scripts/ensemble_search.py --submit       # also write the submission of the selected ensemble
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import DATA_DIR, ROOT, cached_matrices
from src.models import GoalDiffFeature, make_booster, make_goal_regressor, make_ranker
from src.utils import make_submission, save_experiment

REFERENCE = "cat250_s42"


class GoalDiffOrdinal:
    """Ordinal view of the problem: regress the goal difference, then map it to the three results with a
    logistic regression fitted on inner out-of-fold predictions."""

    def fit(self, X, y, goal_diff):
        regressor = make_goal_regressor()
        inner = cross_val_predict(regressor, X, goal_diff, cv=3)
        self.regressor = regressor.fit(X, goal_diff)
        self.link = LogisticRegression(C=1.0).fit(inner.reshape(-1, 1), y)
        return self

    def predict_proba(self, X):
        return self.link.predict_proba(self.regressor.predict(X).reshape(-1, 1))


def _logreg(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))


# name -> (number of top-ranked features, model factory)
CANDIDATES = {
    "cat250_s42": (250, lambda: make_booster("cat")),
    "cat250_s7": (250, lambda: make_booster("cat", seed=7)),
    "cat250_s123": (250, lambda: make_booster("cat", seed=123)),
    "cat100": (100, lambda: make_booster("cat")),
    "cat600": (600, lambda: make_booster("cat")),
    "cat600_s7": (600, lambda: make_booster("cat", seed=7)),
    "cat1000": (1000, lambda: make_booster("cat")),
    "cat1350": (1350, lambda: make_booster("cat")),
    "lgb250": (250, lambda: make_booster("lgb", subsample_freq=1)),
    "lgb600": (600, lambda: make_booster("lgb", subsample_freq=1)),
    "lgb1350": (1350, lambda: make_booster("lgb", subsample_freq=1)),
    "xgb250": (250, lambda: make_booster("xgb")),
    "xgb600": (600, lambda: make_booster("xgb")),
    "logreg100": (100, lambda: _logreg(0.01)),
    "logreg250": (250, lambda: _logreg(0.003)),
    "gd_ordinal": (250, GoalDiffOrdinal),
}


def fit_library(names, X_train, y, goal_diff, X_new):
    """Fit every candidate on the train rows and return its probabilities on `X_new`."""
    step = GoalDiffFeature(pd.Series(goal_diff, index=X_train.index))
    A, B = step.fit_transform(X_train), step.transform(X_new)
    order = np.argsort(make_ranker().fit(A, y).feature_importances_)[::-1]
    A, B = A.to_numpy()[:, order], B.to_numpy()[:, order]
    probas = {}
    for name in names:
        n_features, factory = CANDIDATES[name]
        model, start = factory(), time.time()
        extra = (goal_diff,) if isinstance(model, GoalDiffOrdinal) else ()
        probas[name] = model.fit(A[:, :n_features], y, *extra).predict_proba(B[:, :n_features])
        print(f"  {name} ({time.time() - start:.0f}s)", flush=True)
    return probas


def build_library(library, names, X, y, goal_diff, X_test, folds):
    todo = [n for n in names if not (library / f"test_{n}.npy").exists()]
    if not todo:
        return
    library.mkdir(parents=True, exist_ok=True)
    oof = {n: np.zeros((len(y), 3)) for n in todo}
    for k, (train, val) in enumerate(folds):
        print(f"Fold {k + 1}/{len(folds)}")
        for n, proba in fit_library(todo, X.iloc[train], y[train], goal_diff[train], X.iloc[val]).items():
            oof[n][val] = proba
    print("Full train set")
    for n, proba in fit_library(todo, X, y, goal_diff, X_test).items():
        np.save(library / f"oof_{n}.npy", oof[n])
        np.save(library / f"test_{n}.npy", proba)


def greedy_select(oofs, y, rows, rounds):
    """Forward selection with replacement minimising the log-loss on `rows`. Returns {name: weight}."""
    counts = dict.fromkeys(oofs, 0)
    blend = np.zeros((len(rows), 3))
    for r in range(rounds):
        losses = {n: log_loss(y[rows], (blend * r + p[rows]) / (r + 1), labels=[0, 1, 2]) for n, p in oofs.items()}
        best = min(losses, key=losses.get)
        blend = (blend * r + oofs[best][rows]) / (r + 1)
        counts[best] += 1
    return {n: c / rounds for n, c in counts.items() if c}


def blend_of(weights, probas):
    return sum(w * probas[n] for n, w in weights.items())


def nested_scores(oofs, y, folds, rounds):
    """Accuracy of the ensemble on each fold, with weights chosen on the other folds only."""
    scores = []
    for k, (_, val) in enumerate(folds):
        rows = np.concatenate([other for j, (_, other) in enumerate(folds) if j != k])
        weights = greedy_select(oofs, y, rows, rounds)
        scores.append(accuracy_score(y[val], blend_of(weights, oofs)[val].argmax(axis=1)))
    return np.array(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--rounds", type=int, default=25)
    parser.add_argument("--candidates", nargs="+", choices=CANDIDATES, default=list(CANDIDATES))
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    args = parser.parse_args()

    X, y, goal_diff, X_test, test_ids = cached_matrices(args.data, args.cache)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
    library = args.cache / "library"
    build_library(library, args.candidates, X, y, goal_diff, X_test, folds)

    # TabICL joins the library once benchmark_tabular_fm.py has written its probabilities
    names = [*args.candidates, *(["tabicl"] if (library / "test_tabicl.npy").exists() else [])]
    oofs = {n: np.load(library / f"oof_{n}.npy") for n in names}
    for n, p in sorted(oofs.items(), key=lambda item: log_loss(y, item[1])):
        print(f"{n:12s} accuracy {accuracy_score(y, p.argmax(axis=1)):.4f}  log-loss {log_loss(y, p):.4f}")

    nested = nested_scores(oofs, y, folds, args.rounds)
    print(f"Ensemble, nested CV: {nested.mean():.4f} (folds: {np.round(nested, 4).tolist()})")
    if REFERENCE in oofs:
        single = np.array([accuracy_score(y[val], oofs[REFERENCE][val].argmax(axis=1)) for _, val in folds])
        print(f"Gap against {REFERENCE}: {(nested - single).mean():+.4f}, better on {(nested > single).sum()}/5 folds")

    weights = greedy_select(oofs, y, np.arange(len(y)), args.rounds)
    print(f"Weights chosen on all folds: {weights}")
    if args.submit:
        proba = blend_of(weights, {n: np.load(library / f"test_{n}.npy") for n in weights})
        save_experiment(float(nested.mean()), {"weights": weights, "nested_folds": nested.tolist()},
                        "Greedy ensemble, leak-free nested CV", make_submission(test_ids, proba))


if __name__ == "__main__":
    main()
