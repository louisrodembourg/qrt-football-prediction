"""Is a difference real? Standard errors, paired tests and repeated cross-validation."""

import math

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold


def accuracy_se(accuracy, n):
    """Binomial standard error of one accuracy measured on n matches."""
    return math.sqrt(accuracy * (1 - accuracy) / n)


def paired_gap_se(disagreement, gap, n):
    """Largest standard error of the accuracy gap between two models scored on the SAME n matches.

    Matches predicted alike cancel out: only the share `disagreement` contributes. It is an upper bound
    because some disagreements have both models wrong, which adds nothing to the gap.
    """
    return math.sqrt(max(disagreement - gap**2, 0) / n)


def largest_disagreement_for_significance(gap, n, z=1.96):
    """Two models `gap` apart differ significantly as soon as they disagree on less than this share."""
    return n * (gap / z) ** 2 + gap**2


def corrected_paired_test(differences, test_share):
    """Mean, standard error and p-value of per-fold differences from repeated k-fold CV.

    The folds share training rows, so the usual t-test is far too confident. Nadeau & Bengio (2003) add
    test/train to the variance; `test_share` is 1/k.
    """
    d = np.asarray(differences, dtype=float)
    se = math.sqrt((1 / len(d) + test_share / (1 - test_share)) * d.var(ddof=1))
    p = 1.0 if se == 0 else 2 * stats.t.sf(abs(d.mean() / se), df=len(d) - 1)
    return d.mean(), se, p


def cross_validate(model, X, y, n_splits=5, repeats=1, seed=42, on_fold=None):
    """Per-fold accuracy and log-loss. The splits depend only on `seed`, so two models see the same ones."""
    rows = []
    for repeat in range(repeats):
        folds = StratifiedKFold(n_splits, shuffle=True, random_state=seed + repeat)
        for fold, (train, val) in enumerate(folds.split(X, y)):
            proba = clone(model).fit(X.iloc[train], y[train]).predict_proba(X.iloc[val])
            rows.append({"repeat": repeat, "fold": fold, "accuracy": accuracy_score(y[val], proba.argmax(axis=1)),
                         "log_loss": log_loss(y[val], proba, labels=[0, 1, 2])})
            if on_fold:
                on_fold(rows[-1])
    return pd.DataFrame(rows)
