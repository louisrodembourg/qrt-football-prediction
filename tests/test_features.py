import hashlib

import numpy as np
import pytest

from src.features import FEATURE_SETS, build_features


def test_submitted_features_are_those_of_the_original_code(raw):
    """Names, order and values recorded from the code of commit 310e898 on the same synthetic data. On the
    real team files the two versions were also compared column by column: identical."""
    X = build_features(*raw[:4])
    assert X.shape == (300, 901)
    assert hashlib.sha256("\n".join(X.columns).encode()).hexdigest()[:16] == "2f3b7540ac5d7036"
    assert X.to_numpy().sum() == pytest.approx(3235675543.070922, rel=1e-9)


def test_ratios_and_deltas(raw):
    X = build_features(*raw[:4], feature_set="fixed")
    home, away = "TEAM_GOALS_season_sum_HOME", "TEAM_GOALS_season_sum_AWAY"
    np.testing.assert_allclose(X["DELTA_TEAM_GOALS_season_sum"], X[home] - X[away])
    expected = X[home] / (X["TEAM_SHOTS_TOTAL_season_sum_HOME"] + 1e-6)
    np.testing.assert_allclose(X["HOME_CONVERSION_season_sum"], expected)


def test_season_efficiencies_are_missing_from_the_submitted_set(raw):
    season = {"HOME_CONVERSION_season_average", "DELTA_SHOT_ACCURACY_season_sum"}
    assert not season & set(build_features(*raw[:4], feature_set="submitted"))
    assert season <= set(build_features(*raw[:4], feature_set="fixed"))


def test_duel_opposes_the_attack_to_the_other_goalkeeper(raw):
    X = build_features(*raw[:4], feature_set="matchups")
    home, away = raw[2], raw[3]
    shots = home[(home.ID == 5) & (home.POSITION == "attacker")]["PLAYER_SHOTS_ON_TARGET_season_average"].sum()
    saves = away[(away.ID == 5) & (away.POSITION == "goalkeeper")]["PLAYER_SAVES_season_average"].sum()
    assert X.loc[X.ID == 5, "DUEL_ATT_HOME_GK_AWAY_season_average"].item() == shots - saves


def test_players_without_a_position(raw):
    home = raw[2].copy()
    home.loc[home.POSITION == "defender", "POSITION"] = np.nan
    tables = (raw[0], raw[1], home, raw[3])
    assert not any("P_HOME_unknown" in c for c in build_features(*tables, feature_set="fixed"))
    X = build_features(*tables, feature_set="everyone")
    lost = home[(home.ID == 3) & home.POSITION.isna()]["PLAYER_SAVES_season_sum"].sum()
    assert X.loc[X.ID == 3, "P_HOME_unknown_PLAYER_SAVES_season_sum_sum"].item() == lost


@pytest.mark.parametrize("feature_set", FEATURE_SETS)
def test_no_target_nor_text_in_the_features(raw, feature_set):
    X = build_features(*raw[:4], feature_set=feature_set)
    assert len(X) == len(raw[0]) and not X.columns.duplicated().any()
    assert not [c for c in X if "GOAL_DIFF" in c or c in ("HOME_WINS", "DRAW", "AWAY_WINS")]
    assert (X.dtypes.map(lambda t: t.kind) != "O").all()
