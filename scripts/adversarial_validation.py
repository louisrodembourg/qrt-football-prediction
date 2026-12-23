"""
Adversarial validation: a classifier tells train from test matches, so cross-validation on the train set does
not estimate the online score. This script:

1. scores how "test-like" each train match is (out-of-fold train-versus-test classifier);
2. keeps the most test-like quarter as a proxy validation set;
3. compares feature sets on that proxy: all, team only, and all minus the most shifted features.

    python scripts/adversarial_validation.py
    python scripts/adversarial_validation.py --submit team_only --top 250
"""

import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import DATA_DIR, ROOT, cached_matrices
from src.evaluation import accuracy_se
from src.models import GoalDiffFeature, make_booster, make_ranker
from src.utils import make_submission, save_experiment

VAL_SHARE = 0.25  # share of the most test-like train matches used as validation
SEEDS = (42, 7, 123)


def adversarial_scores(X, X_test):
    """Out-of-fold probability that each train row belongs to the test set."""
    both = np.vstack([X, X_test])
    is_test = np.r_[np.zeros(len(X)), np.ones(len(X_test))]
    classifier = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, colsample_bytree=0.3,
                                    random_state=0, verbose=-1, n_jobs=-1)
    p = cross_val_predict(classifier, both, is_test, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                          method="predict_proba")[:, 1]
    print(f"Adversarial AUC (train vs test): {roc_auc_score(is_test, p):.4f}")
    return p[:len(X)]


def fit_predict(X_train, y, goal_diff, X_new, n_top, seeds=(42,)):
    """CatBoost on the n_top best-ranked features plus PRED_GOAL_DIFF, averaged over seeds."""
    top = X_train.columns[np.argsort(make_ranker().fit(X_train, y).feature_importances_)[::-1][:n_top]]
    step = GoalDiffFeature(pd.Series(goal_diff, index=X_train.index))
    f_train, f_new = (part[["PRED_GOAL_DIFF"]] for part in (step.fit_transform(X_train), step.transform(X_new)))
    A, B = X_train[top].join(f_train), X_new[top].join(f_new)
    return np.mean([make_booster("cat", seed=s).fit(A, y).predict_proba(B) for s in seeds], axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--submit", choices=["all", "team_only", "ks<0.10", "ks<0.05"],
                        help="feature set to fit on the full train set and submit")
    parser.add_argument("--top", type=int, nargs="+", default=[250, 1350])
    parser.add_argument("--team-only", action="store_true", help="ignore the player files")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    args = parser.parse_args()

    X, y, goal_diff, X_test, test_ids = cached_matrices(args.data, args.cache, players=not args.team_only)
    test_like = adversarial_scores(X, X_test)
    val = test_like >= np.quantile(test_like, 1 - VAL_SHARE)

    shift = pd.Series({c: ks_2samp(X[c], X_test[c]).statistic for c in X.columns})
    print(f"Kolmogorov-Smirnov shift: median {shift.median():.3f}, {(shift > 0.10).mean():.0%} of columns above 0.10")
    feature_sets = {
        "all": X.columns,
        "team_only": [c for c in X.columns if not any(tag in c for tag in ("P_HOME", "P_AWAY", "PLAYER"))],
        "ks<0.10": shift.index[shift < 0.10],
        "ks<0.05": shift.index[shift < 0.05],
    }

    print(f"\nProxy validation: {val.sum()} matches, accuracy ± {accuracy_se(0.5, val.sum()):.4f} (standard error)")
    proxy = {}
    for name in [args.submit] if args.submit else feature_sets:
        columns = list(feature_sets[name])
        for n_top in sorted({min(n, len(columns)) for n in args.top}):
            p = fit_predict(X.loc[~val, columns], y[~val], goal_diff[~val], X.loc[val, columns], n_top)
            proxy[name] = accuracy_score(y[val], p.argmax(axis=1))
            print(f"{name:10s} ({len(columns):4d} columns) top{n_top:<5d} accuracy {proxy[name]:.4f}  "
                  f"log-loss {log_loss(y[val], p, labels=[0, 1, 2]):.4f}", flush=True)

    if args.submit:
        columns = list(feature_sets[args.submit])
        p = fit_predict(X[columns], y, goal_diff, X_test[columns], n_top, SEEDS)
        save_experiment(proxy[args.submit], {"feature_set": args.submit, "top": n_top, "seeds": SEEDS},
                        f"CatBoost {args.submit} top{n_top} (score = adversarial proxy validation)",
                        make_submission(test_ids, p))


if __name__ == "__main__":
    main()
