"""Feature engineering: one row per match, from team statistics and a variable number of players.

Column vocabulary: a raw statistic is `TEAM_<STAT>_<SCOPE>`, where the scope is a window and an
aggregate (`season_sum`, `5_last_match_average`...). Sides are suffixes for teams (`..._HOME`) and
prefixes for players (`P_HOME_<position>_...`).
"""

import numpy as np
import pandas as pd

EPS = 1e-6

RECENT = ["5_last_match_average", "5_last_match_std", "5_last_match_sum"]
SEASON = ["season_average", "season_std", "season_sum"]

# - "submitted": the columns behind the published scores, with the gaps of the original code (see
#   docs/gbdt_pipeline.md): no efficiency over the season, no player-level comparison;
# - "fixed": plus the efficiencies over the season;
# Then one idea at a time on top of "fixed":
# - "matchups": player-level comparisons between the two sides;
# - "everyone": the 18 % of player rows without a position, ignored so far, become a position of their own;
# - "missing": absent statistics stay missing instead of becoming 0, the worst value (boosted trees only).
FEATURE_SETS = ("submitted", "fixed", "matchups", "everyone", "missing")

# Home / away ratio of the same statistic
RATIO_STATS = ["BALL_POSSESSION", "ATTACKS", "DANGEROUS_ATTACKS", "SHOTS_TOTAL", "SHOTS_ON_TARGET",
               "SHOTS_INSIDEBOX", "PASSES", "SUCCESSFUL_PASSES", "CORNERS"]

# Efficiency of one team: name -> (numerator, denominator). They separate quality from volume.
EFFICIENCIES = {
    "SHOT_ACCURACY": ("SHOTS_ON_TARGET", "SHOTS_TOTAL"),
    "CONVERSION": ("GOALS", "SHOTS_TOTAL"),
    "INSIDEBOX_SHARE": ("SHOTS_INSIDEBOX", "SHOTS_TOTAL"),
    "DANGER_RATIO": ("DANGEROUS_ATTACKS", "ATTACKS"),
    "PASS_COMPLETION": ("SUCCESSFUL_PASSES", "PASSES"),
}


def _ratio(a, b):
    return a / (b + EPS)


def aggregate_players_by_position(player_df, prefix):
    """Mean and sum of every player statistic, per match and position. Rows without a position are ignored."""
    stats = [c for c in player_df.select_dtypes(include=[np.number]).columns if c != "ID"]
    table = player_df.groupby(["ID", "POSITION"])[stats].agg(["mean", "sum"])
    table.columns = [f"{stat}_{agg}" for stat, agg in table.columns]
    table = table.unstack(level="POSITION").copy()
    table.columns = [f"{prefix}_{position}_{stat}" for stat, position in table.columns]
    return table.reset_index()


def _scopes(df, stat):
    start, end = f"TEAM_{stat}_", "_HOME"
    return sorted(c[len(start):-len(end)] for c in df.columns if c.startswith(start) and c.endswith(end))


def _team_features(df, scopes):
    """Ratios, efficiencies and attack-versus-goalkeeper comparisons."""
    new = {}

    def stat(name, scope, side):
        return df[f"TEAM_{name}_{scope}_{side}"]

    for name in RATIO_STATS:
        for scope in _scopes(df, name):
            new[f"RATIO_TEAM_{name}_{scope}"] = _ratio(stat(name, scope, "HOME"), stat(name, scope, "AWAY"))
    for scope in _scopes(df, "BALL_POSSESSION"):
        home, away = stat("BALL_POSSESSION", scope, "HOME"), stat("BALL_POSSESSION", scope, "AWAY")
        new[f"HOME_POSSESSION_SHARE_{scope}"] = _ratio(home, home + away)

    for scope in scopes:
        for name, (num, den) in EFFICIENCIES.items():
            home, away = (_ratio(stat(num, scope, side), stat(den, scope, side)) for side in ("HOME", "AWAY"))
            new[f"HOME_{name}_{scope}"], new[f"AWAY_{name}_{scope}"] = home, away
            new[f"DELTA_{name}_{scope}"] = home - away

        shots_h, shots_a, saves_h, saves_a = (
            stat(s, scope, side) for s in ("SHOTS_ON_TARGET", "SAVES") for side in ("HOME", "AWAY"))
        new[f"CROSS_HOME_SOT_minus_AWAY_SAVES_{scope}"] = shots_h - saves_a
        new[f"CROSS_AWAY_SOT_minus_HOME_SAVES_{scope}"] = shots_a - saves_h
        home, away = _ratio(saves_h, shots_a), _ratio(saves_a, shots_h)
        new[f"HOME_SAVES_PER_SOT_FACED_{scope}"], new[f"AWAY_SAVES_PER_SOT_FACED_{scope}"] = home, away
        new[f"DELTA_SAVES_PER_SOT_FACED_{scope}"] = home - away
    return new


def _momentum(df, team_columns):
    """Recent form minus season level: positive when a team is doing better than usual."""
    new = {}
    for col in team_columns:
        if not col.endswith("_season_average"):
            continue
        stat = col.removesuffix("_season_average")
        for side in ("HOME", "AWAY"):
            recent = f"{stat}_5_last_match_average_{side}"
            if recent in df.columns:
                new[f"MOMENTUM_{stat}_{side}"] = df[recent] - df[f"{col}_{side}"]
    return new


def _squad_totals(df):
    """Home minus away, all positions together: duels won and key passes."""
    new = {}
    for name, stat in (("PHYSICAL_DOMINANCE", "PLAYER_DUELS_WON"), ("CREATIVITY_DIFF", "PLAYER_KEY_PASSES")):
        home, away = ([c for c in df.columns if side in c and stat in c and "sum" in c]
                      for side in ("P_HOME", "P_AWAY"))
        if home:
            new[name] = df[home].sum(axis=1) - df[away].sum(axis=1)
    return new


def _player_matchups(df):
    """Shots on target of the attackers against the saves of the opposing goalkeeper, then home minus away
    for every position statistic."""
    new = {}
    for scope in ("season_average", "5_last_match_average"):
        for home, away in (("HOME", "AWAY"), ("AWAY", "HOME")):
            new[f"DUEL_ATT_{home}_GK_{away}_{scope}"] = (
                df[f"P_{home}_attacker_PLAYER_SHOTS_ON_TARGET_{scope}_sum"]
                - df[f"P_{away}_goalkeeper_PLAYER_SAVES_{scope}_sum"])
    for col in [c for c in df.columns if c.startswith("P_HOME_")]:
        name = col.removeprefix("P_HOME_")
        if f"P_AWAY_{name}" in df.columns:
            new[f"DELTA_P_{name}"] = df[col] - df[f"P_AWAY_{name}"]
    return new


def _add(df, new):
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


def build_features(team_home, team_away, player_home=None, player_away=None, feature_set="submitted"):
    """Feature matrix of a set of matches, with an `ID` column, in the row order of `team_home`.
    Without player tables, team features only. `feature_set` is one of FEATURE_SETS."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set: {feature_set}")
    df = team_home.merge(team_away, on="ID", suffixes=("_HOME", "_AWAY"))
    for players, prefix in ((player_home, "P_HOME"), (player_away, "P_AWAY")):
        if players is not None:
            if feature_set == "everyone":
                players = players.assign(POSITION=players["POSITION"].fillna("unknown"))
            df = df.merge(aggregate_players_by_position(players, prefix), on="ID", how="left")
    df = df.select_dtypes(include=[np.number])
    if feature_set != "missing":
        df = df.fillna(0)

    df = _add(df, _team_features(df, RECENT if feature_set == "submitted" else RECENT + SEASON))
    df = _add(df, _momentum(df, team_home.columns))
    df = _add(df, _squad_totals(df))
    if feature_set == "matchups" and player_home is not None:
        df = _add(df, _player_matchups(df))

    stats = sorted({c.replace("_HOME", "") for c in df.columns if "_HOME" in c})
    df = _add(df, {f"DELTA_{s}": df[f"{s}_HOME"] - df[f"{s}_AWAY"]
                   for s in stats if f"{s}_HOME" in df.columns and f"{s}_AWAY" in df.columns})
    df = df.drop(columns=["DELTA_TEAM_GAME_WON_season_sum", "DELTA_TEAM_GAME_LOST_season_sum"], errors="ignore")

    # Constant-zero and quasi-empty columns
    return df.loc[:, (df == 0).mean() < 0.995].copy()  # copy: one contiguous block
