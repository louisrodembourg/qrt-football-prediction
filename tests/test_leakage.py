"""The two leaks this project had: targets joined or fitted outside the cross-validation fold."""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

from src.data import align_to, correlated_columns, prepare_matrices
from src.models import GoalDiffFeature, build_model


@pytest.fixture(scope="module")
def matrices(raw):
    return prepare_matrices(raw)


def test_targets_follow_the_match_id_not_the_row_order(raw, matrices):
    shuffled = list(raw)
    shuffled[4], shuffled[5] = raw[4].sample(frac=1, random_state=0), raw[5].sample(frac=1, random_state=1)
    _, y, goal_diff, _, _ = prepare_matrices(tuple(shuffled))
    np.testing.assert_array_equal(y, matrices[1])
    np.testing.assert_array_equal(goal_diff, matrices[2])
    np.testing.assert_array_equal(np.sign(goal_diff) + 1, y)  # 0 away, 1 draw, 2 home


def test_a_match_without_target_is_an_error(raw):
    with pytest.raises(ValueError, match="1 matches have no target"):
        align_to(raw[0]["ID"], raw[4].iloc[1:])


def test_goal_difference_of_validation_rows_changes_nothing_in_the_fold(matrices):
    """Scramble the goal differences of the validation rows: every feature of the fold must stay the same.
    With PRED_GOAL_DIFF computed before the split, as in the original code, the train rows change."""
    X, _, goal_diff, _, _ = matrices
    X = X.iloc[:, :20]
    train, val = np.arange(0, 200), np.arange(200, 300)
    scrambled = goal_diff.copy()
    scrambled[val] = np.random.default_rng(0).integers(-50, 50, len(val))

    def fold_features(goals):
        step = GoalDiffFeature(pd.Series(goals), regressor=LinearRegression())
        return pd.concat([step.fit_transform(X.iloc[train]), step.transform(X.iloc[val])])

    pd.testing.assert_frame_equal(fold_features(goal_diff), fold_features(scrambled))

    def original(goals):
        return GoalDiffFeature(pd.Series(goals), regressor=LinearRegression()).fit_transform(X)

    assert not np.allclose(original(goal_diff).iloc[train], original(scrambled).iloc[train])


def test_train_rows_get_out_of_fold_predictions(matrices):
    """With a regressor that predicts the train mean, out-of-fold means differ from the overall mean."""
    X, _, goal_diff, _, _ = matrices
    feature = GoalDiffFeature(pd.Series(goal_diff), regressor=DummyRegressor()).fit_transform(X)["PRED_GOAL_DIFF"]
    expected = [np.delete(goal_diff, np.arange(k * 60, (k + 1) * 60)).mean() for k in range(5)]
    np.testing.assert_allclose(feature.iloc[::60], expected)


def test_selection_and_goal_difference_are_inside_the_pipeline(matrices):
    assert [name for name, _ in build_model("cat", matrices[2]).steps] == ["goal_diff", "select", "model"]


def test_correlated_columns_keeps_the_first_of_each_pair():
    a = np.arange(10.0)
    X = pd.DataFrame({"a": a, "twice_a": 2 * a, "noise": np.sin(a * 7), "constant": 1.0})
    assert correlated_columns(X) == ["twice_a"]
