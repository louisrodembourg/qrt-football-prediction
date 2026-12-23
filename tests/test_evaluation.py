import math

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    accuracy_se,
    corrected_paired_test,
    cross_validate,
    largest_disagreement_for_significance,
    paired_gap_se,
)
from src.models import build_model


def test_accuracy_se_matches_a_simulation():
    draws = np.random.default_rng(0).binomial(25368, 0.4913, 20000) / 25368
    assert accuracy_se(0.4913, 25368) == pytest.approx(draws.std(), rel=0.02)


def test_paired_gap_se_matches_a_simulation():
    """Two models that differ on 8 % of the matches: 4.2 % won by one, 3.8 % by the other."""
    draws = np.random.default_rng(0).multinomial(25368, [0.042, 0.038, 0.92], 20000)
    gaps = (draws[:, 0] - draws[:, 1]) / 25368
    assert paired_gap_se(0.08, 0.004, 25368) == pytest.approx(gaps.std(), rel=0.02)


def test_significance_threshold_is_the_inverse_of_the_paired_error():
    limit = largest_disagreement_for_significance(0.004, 25368)
    assert 0.004 / paired_gap_se(limit, 0.004, 25368) == pytest.approx(1.96)


def test_corrected_test_is_more_cautious_than_the_naive_one():
    differences = np.random.default_rng(0).normal(0.002, 0.004, 15)
    mean, se, p = corrected_paired_test(differences, 1 / 5)
    naive = differences.std(ddof=1) / math.sqrt(15)
    assert mean == pytest.approx(differences.mean())
    assert se == pytest.approx(naive * math.sqrt(1 + 15 * 0.25))
    assert 0 < p < 1
    assert corrected_paired_test(np.zeros(5), 0.2)[2] == 1.0


def test_every_model_sees_the_same_folds(raw):
    X, y = np.zeros((300, 1)), raw[4][["AWAY_WINS", "DRAW", "HOME_WINS"]].to_numpy().argmax(axis=1)
    first, second = (cross_validate(build_model("majority", None), pd.DataFrame(X), y, repeats=2) for _ in range(2))
    assert first.equals(second) and len(first) == 10
    assert first["accuracy"].mean() == pytest.approx((y == np.bincount(y).argmax()).mean(), abs=0.01)
