"""Models. Everything fitted (goal-difference feature, feature selection, stacking) lives in one
sklearn Pipeline, so cross-validation refits all of it on the train rows of each fold."""

import os
from functools import partial

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
N_JOBS = int(os.environ.get("N_JOBS", -1))  # threads per model

# Two configurations of the same pipeline:
# - "submitted": the one of the 0.4913 online score (commit 4eebc09, hyperparameters from Optuna);
# - "regularised": shallower trees, stronger penalties and 250 features, used by the benchmarks since.
CONFIGS = {
    "submitted": {
        "n_features": 1350,
        "meta_C": 1.0,
        "lgb": {"n_estimators": 675, "learning_rate": 0.006921430104787609, "num_leaves": 96, "max_depth": 18,
                "subsample": 0.9451510441002412, "colsample_bytree": 0.7349031047131501, "min_child_samples": 53,
                "reg_alpha": 0.018217537238705006, "reg_lambda": 8.02527438958144},
        "xgb": {"n_estimators": 463, "learning_rate": 0.013621254775271107, "max_depth": 3,
                "subsample": 0.5465452013828958, "colsample_bytree": 0.5113398671313254, "min_child_weight": 2,
                "gamma": 2.3773484745997786, "reg_alpha": 0.7854236780369659, "reg_lambda": 3.5901935424101845},
        "cat": {"iterations": 1041, "learning_rate": 0.018811897562003008, "depth": 10,
                "subsample": 0.7912439842621549, "rsm": 0.6, "l2_leaf_reg": 2.2707122819052272,
                "random_strength": 2.2811358187843416, "border_count": 101},
    },
    "regularised": {
        "n_features": 250,
        "meta_C": 0.1,
        "lgb": {"n_estimators": 300, "learning_rate": 0.015, "num_leaves": 31, "max_depth": 6, "subsample": 0.8,
                "colsample_bytree": 0.6, "min_child_samples": 100, "reg_alpha": 10.0, "reg_lambda": 20.0},
        "xgb": {"n_estimators": 300, "learning_rate": 0.02, "max_depth": 4, "subsample": 0.8,
                "colsample_bytree": 0.6, "min_child_weight": 5, "gamma": 1.0, "reg_alpha": 5.0, "reg_lambda": 10.0},
        "cat": {"iterations": 800, "learning_rate": 0.02, "depth": 6, "subsample": 0.8, "rsm": 0.6,
                "l2_leaf_reg": 10.0, "random_strength": 5.0, "border_count": 101},
    },
}
BOOSTERS = ("lgb", "xgb", "cat")
MODELS = ("majority", "logreg", "screen", *BOOSTERS, "stack")


def make_booster(name, config="regularised", seed=SEED, **overrides):
    params = {**CONFIGS[config][name], **overrides}
    if name == "lgb":
        return lgb.LGBMClassifier(**params, random_state=seed, verbose=-1, n_jobs=N_JOBS)
    if name == "xgb":
        return xgb.XGBClassifier(**params, random_state=seed, eval_metric="mlogloss", tree_method="hist", n_jobs=N_JOBS)
    return CatBoostClassifier(**params, random_seed=seed, bootstrap_type="Bernoulli", verbose=0,
                              thread_count=N_JOBS, allow_writing_files=False)


def make_goal_regressor(seed=SEED, iterations=500):
    return CatBoostRegressor(iterations=iterations, depth=6, learning_rate=0.05, loss_function="RMSE",
                             random_seed=seed, verbose=0, thread_count=N_JOBS, allow_writing_files=False)


def make_ranker():
    """Small LightGBM whose gain importances rank the features."""
    return lgb.LGBMClassifier(n_estimators=100, learning_rate=0.05, num_leaves=31, importance_type="gain",
                              random_state=SEED, verbose=-1, n_jobs=N_JOBS)


def _at_most(X, n_features):
    return min(n_features, X.shape[1])


def make_selector(n_features):
    """Keep the `n_features` best-ranked columns, or all of them when there are fewer."""
    return SelectFromModel(make_ranker(), max_features=partial(_at_most, n_features=n_features), threshold=-np.inf)


class GoalDiffFeature(TransformerMixin, BaseEstimator):
    """Add PRED_GOAL_DIFF, the goal difference predicted by a regressor.

    The goal difference contains the result, so it is a target: rows used to fit get out-of-fold
    predictions, and new rows get the prediction of a regressor fitted on the fit rows only. As a pipeline
    step this happens again inside every cross-validation fold; computing the column once on the whole
    train set (the original code) let the validation rows influence the feature of the training rows.

    `goal_diff` is a Series indexed like the matches; X must be a DataFrame that keeps this index.
    """

    def __init__(self, goal_diff, regressor=None, cv=5):
        self.goal_diff = goal_diff
        self.regressor = regressor
        self.cv = cv

    def fit(self, X, y=None):
        regressor = make_goal_regressor() if self.regressor is None else clone(self.regressor)
        self.regressor_ = regressor.fit(X, self.goal_diff.loc[X.index])
        return self

    def fit_transform(self, X, y=None):
        self.fit(X)
        out_of_fold = cross_val_predict(clone(self.regressor_), X, self.goal_diff.loc[X.index], cv=KFold(self.cv))
        return X.assign(PRED_GOAL_DIFF=out_of_fold)

    def transform(self, X):
        return X.assign(PRED_GOAL_DIFF=self.regressor_.predict(X))


def build_model(name, goal_diff, config="regularised", seed=SEED):
    """Unfitted pipeline for a name of MODELS.

    `majority` and `logreg` are the baselines to beat. `screen` is a single LightGBM on all the features,
    without selection nor PRED_GOAL_DIFF: about ten times cheaper, it is there to compare feature sets.
    """
    if name == "majority":
        return DummyClassifier(strategy="prior")
    if name == "logreg":
        # The penalty is chosen on the train rows of the fold, never on the validation ones
        return make_pipeline(StandardScaler(), LogisticRegressionCV(
            Cs=np.logspace(-5, -3, 5), cv=StratifiedKFold(3), scoring="neg_log_loss", max_iter=2000))
    if name == "screen":
        # Column-wise histograms: same model, 2.5 times faster on this many columns
        return make_booster("lgb", config, seed, colsample_bytree=0.1, force_col_wise=True)
    if name == "stack":
        model = StackingClassifier([(b, make_booster(b, config, seed)) for b in BOOSTERS],
                                   final_estimator=LogisticRegression(C=CONFIGS[config]["meta_C"]), cv=5)
    else:
        model = make_booster(name, config, seed)
    return Pipeline([("goal_diff", GoalDiffFeature(pd.Series(goal_diff))),
                     ("select", make_selector(CONFIGS[config]["n_features"])),
                     ("model", model)])
