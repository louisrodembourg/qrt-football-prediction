"""Synthetic data with the schema of the QRT challenge files.

The challenge data cannot be redistributed, so tests and CI run on random numbers laid out like
the real CSVs. Scores obtained on them mean nothing and must never be reported.

    python -m tests.synthetic /tmp/fake_qrt     # writes a data/ folder usable with --data
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

TEAM_STATS = ["SHOTS_TOTAL", "SHOTS_INSIDEBOX", "SHOTS_ON_TARGET", "PASSES", "SUCCESSFUL_PASSES",
              "SUCCESSFUL_PASSES_PERCENTAGE",
              "SAVES", "CORNERS", "BALL_POSSESSION", "ATTACKS", "DANGEROUS_ATTACKS", "GOALS",
              "GAME_WON", "GAME_LOST"]
PLAYER_STATS = ["SHOTS_ON_TARGET", "SAVES", "DUELS_WON", "KEY_PASSES", "PUNCHES"]
SCOPES = [f"{window}_{agg}" for window in ("season", "5_last_match") for agg in ("sum", "average", "std")]
# Lower case, as in the real files (see experiments/logs/adversarial_validation.log)
SQUAD = ["goalkeeper"] + ["defender"] * 4 + ["midfielder"] * 3 + ["attacker"] * 3


def _team(ids, strength, rng, train):
    cols = {f"TEAM_{s}_{sc}": np.clip(np.round(5 + strength + rng.normal(0, 2, len(ids))), 0, 10)
            for s in TEAM_STATS for sc in SCOPES}
    names = {"LEAGUE": "L1", "TEAM_NAME": [f"T{i % 20}" for i in ids]} if train else {}
    return pd.DataFrame({"ID": ids, **names, **cols})


def _players(ids, strength, rng, train):
    n = len(ids) * len(SQUAD)
    cols = {f"PLAYER_{s}_{sc}": np.clip(np.round(5 + np.repeat(strength, len(SQUAD)) + rng.normal(0, 3, n)), 0, 10)
            for s in PLAYER_STATS for sc in SCOPES}
    names = {"LEAGUE": "L1", "TEAM_NAME": "T", "PLAYER_NAME": "P"} if train else {}
    return pd.DataFrame({"ID": np.repeat(ids, len(SQUAD)), **names, "POSITION": SQUAD * len(ids), **cols})


def make_data(n_train=300, n_test=120, seed=0):
    """Same tuple as `src.data.load_data`. Home and away strengths drive both the stats and the result."""
    rng = np.random.default_rng(seed)
    parts, goal_diff = [], None
    for train, ids in ((True, np.arange(n_train)), (False, np.arange(n_train, n_train + n_test))):
        home, away = rng.normal(0, 1, len(ids)), rng.normal(0, 1, len(ids))
        parts.append((_team(ids, home, rng, train), _team(ids, away, rng, train),
                      _players(ids, home, rng, train), _players(ids, away, rng, train)))
        if train:
            goal_diff = np.round(0.3 + home - away + rng.normal(0, 1.2, len(ids))).astype(int)
    ids = np.arange(n_train)
    y = pd.DataFrame({"ID": ids, "HOME_WINS": (goal_diff > 0).astype(int), "DRAW": (goal_diff == 0).astype(int),
                      "AWAY_WINS": (goal_diff < 0).astype(int)})
    y_supp = pd.DataFrame({"ID": ids, "GOAL_DIFF_HOME_AWAY": goal_diff})
    return (*parts[0], y, y_supp, *parts[1])


def write_data(root, **kwargs):
    root = Path(root)
    (th, ta, ph, pa, y, y_supp, th2, ta2, ph2, pa2) = make_data(**kwargs)
    files = {"Y_train.csv": y, "benchmark_and_extras/Y_train_supp.csv": y_supp}
    for split, frames in (("Train", (th, ta, ph, pa)), ("Test", (th2, ta2, ph2, pa2))):
        for name, df in zip(("home_team", "away_team", "home_player", "away_player"), frames, strict=True):
            files[f"{split}_Data/{split.lower()}_{name}_statistics_df.csv"] = df
    for name, df in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(root / name, index=False)


if __name__ == "__main__":
    write_data(sys.argv[1])
