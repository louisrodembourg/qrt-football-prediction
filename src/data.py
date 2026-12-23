"""Loading of the challenge files, and the matrices shared by every script."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.features import build_features

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

# Class k of every model and of every probability column
CLASSES = ["AWAY_WINS", "DRAW", "HOME_WINS"]


def _read_statistics(path):
    """One statistics file. Player files hold about 240k rows x 300 columns: read numbers as float32."""
    columns = pd.read_csv(path, nrows=0).columns
    numbers = {c: "float32" for c in columns if c.startswith(("TEAM_", "PLAYER_")) and not c.endswith("_NAME")}
    keep = ["ID", *(["POSITION"] if "POSITION" in columns else []), *numbers]
    return pd.read_csv(path, usecols=keep, dtype=numbers)


def load_data(base_path=DATA_DIR, players=True, test=True):
    """Return the ten raw tables: team home/away, player home/away and the two targets for the train
    set, then the four statistics tables of the test set.

    `players=False` leaves the player tables out and `test=False` the test tables (None instead): scoring a
    model in cross-validation needs no test set.
    """
    base = Path(base_path)

    def stats(split, wanted=True):
        return [_read_statistics(base / f"{split}_Data" / f"{split.lower()}_{side}_{level}_statistics_df.csv")
                if wanted and (players or level == "team") else None
                for level in ("team", "player") for side in ("home", "away")]

    targets = [pd.read_csv(base / "Y_train.csv"), pd.read_csv(base / "benchmark_and_extras" / "Y_train_supp.csv")]
    return (*stats("Train"), *targets, *stats("Test", test))


def align_to(ids, target):
    """Rows of `target` in the order of `ids`. Feature rows and targets come from different files:
    joining them on ID, not on position, makes a reordered file harmless and a missing one an error."""
    if target["ID"].duplicated().any():
        raise ValueError("Duplicated match ID in the target file")
    aligned = target.set_index("ID").reindex(ids)
    if aligned.isna().any().any():
        raise ValueError(f"{int(aligned.isna().any(axis=1).sum())} matches have no target")
    return aligned.reset_index()


def correlated_columns(X, threshold=0.95):
    """Columns to drop so that no remaining pair exceeds `threshold` (keeps the first of each pair)."""
    with np.errstate(invalid="ignore", divide="ignore"):  # a constant column has no correlation: it is kept
        corr = np.abs(np.corrcoef(X.fillna(0).to_numpy(dtype=np.float64), rowvar=False))
    upper = np.triu(corr, k=1)
    return X.columns[(upper > threshold).any(axis=0)].tolist()


def prepare_matrices(raw, feature_set="submitted"):
    """Features and targets, everything short of what must be fitted inside a fold.

    Returns X, y (0 away, 1 draw, 2 home), goal_diff, X_test, test_ids; the last two are None without test
    tables. The correlation filter looks at all the train rows but never at a target, so it cannot leak a
    result into the validation folds.
    """
    y_raw, y_supp, test_tables = raw[4], raw[5], raw[6:]
    X = build_features(*raw[:4], feature_set=feature_set)
    ids = X.pop("ID")
    X = X.drop(columns=correlated_columns(X)).reset_index(drop=True)
    y = align_to(ids, y_raw)[CLASSES].to_numpy().argmax(axis=1)
    goal_diff = align_to(ids, y_supp)["GOAL_DIFF_HOME_AWAY"].to_numpy(dtype=float)
    if test_tables[0] is None:
        return X, y, goal_diff, None, None

    X_test = build_features(*test_tables, feature_set=feature_set)
    test_ids = X_test.pop("ID").reset_index(drop=True)
    X, X_test = X.align(X_test.reset_index(drop=True), join="inner", axis=1)
    return X, y, goal_diff, X_test, test_ids


def cached_matrices(data_dir=DATA_DIR, cache_dir=ROOT / "cache", players=True):
    """`prepare_matrices`, computed once and pickled: building the features takes minutes on the real data."""
    path = Path(cache_dir) / ("matrices.pkl" if players else "matrices_team.pkl")
    if path.exists():
        print(f"Loading {path}")
        return pd.read_pickle(path)
    matrices = prepare_matrices(load_data(data_dir, players))
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(matrices, path)
    return matrices
