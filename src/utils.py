"""Logging of the runs and writing of the submissions."""

import datetime
import json
import subprocess

import numpy as np
import pandas as pd

from src.data import CLASSES, ROOT

RUNS_DIR = ROOT / "experiments" / "runs"
SUBMISSIONS_DIR = ROOT / "submission"


def _git_commit():
    out = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT, check=False,
                         capture_output=True, text=True)
    return out.stdout.strip() or None


def make_submission(test_ids, proba):
    """One-hot table expected by the challenge, from the (n, 3) probabilities in the order of CLASSES."""
    one_hot = np.eye(3, dtype=int)[np.asarray(proba).argmax(axis=1)]
    table = pd.DataFrame(one_hot, columns=CLASSES)[CLASSES[::-1]]
    table.insert(0, "ID", np.asarray(test_ids))
    return table


def save_experiment(cv_score, params, description, submission=None, folder=RUNS_DIR):
    """Log a run as JSON, with the commit that produced it; write its submission under the same name."""
    folder.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"cv{cv_score:.4f}_{timestamp}"
    record = {"timestamp": timestamp, "commit": _git_commit(), "cv_score": cv_score, "description": description,
              "parameters": params, "status": "SCORED" if submission is None else "SUBMISSION"}
    path = folder / f"conf_{name}.json"
    path.write_text(json.dumps(record, indent=4))
    print(f"Run logged: {path}")
    if submission is not None:
        SUBMISSIONS_DIR.mkdir(exist_ok=True)
        submission.to_csv(SUBMISSIONS_DIR / f"sub_{name}.csv", index=False)
        print(f"Submission written: {SUBMISSIONS_DIR / f'sub_{name}.csv'}")
    return path
