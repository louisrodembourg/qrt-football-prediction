"""End-to-end runs of the scripts on synthetic data, with a handful of trees."""

import json
import sys

import numpy as np
import pandas as pd
import pytest

from scripts import (
    adversarial_validation,
    compare_models,
    compare_submissions,
    ensemble_search,
    run_pipeline,
    summarize_experiments,
)
from src import models, utils
from tests.synthetic import write_data


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    write_data(tmp_path / "data")
    for config in models.CONFIGS.values():
        for booster, trees in (("lgb", "n_estimators"), ("xgb", "n_estimators"), ("cat", "iterations")):
            monkeypatch.setitem(config[booster], trees, 5)
    monkeypatch.setattr(models, "make_goal_regressor", lambda seed=42: models.CatBoostRegressor(
        iterations=5, verbose=0, allow_writing_files=False))
    monkeypatch.setattr(utils, "SUBMISSIONS_DIR", tmp_path / "submission")
    monkeypatch.setattr(utils.save_experiment, "__defaults__", (None, tmp_path / "runs"))
    return tmp_path


def run(monkeypatch, module, *arguments):
    monkeypatch.setattr(sys, "argv", [module.__name__, *map(str, arguments)])
    module.main()


@pytest.mark.parametrize("arguments", [("--config", "submitted"), ("--features", "matchups"), ("--team-only",)])
def test_pipeline_writes_a_valid_submission(workspace, monkeypatch, arguments):
    model = "stack" if arguments[0] == "--config" else "cat"
    run(monkeypatch, run_pipeline, "--model", model, "--data", workspace / "data", "--submit", *arguments)
    submission = pd.read_csv(next((workspace / "submission").glob("*.csv")))
    assert submission.columns.tolist() == ["ID", "HOME_WINS", "DRAW", "AWAY_WINS"]
    assert submission["ID"].tolist() == list(range(300, 420))
    assert (submission.iloc[:, 1:].sum(axis=1) == 1).all()
    log = json.loads(next((workspace / "runs").glob("*.json")).read_text())
    assert log["parameters"]["model"] == model and log["commit"]


def test_compare_models_resumes_and_prints_paired_gaps(workspace, monkeypatch, capsys):
    options = ("--name", "t", "--repeats", 1, "--data", workspace / "data", "--output", workspace)
    run(monkeypatch, compare_models, *options, "--models", "logreg@team")
    run(monkeypatch, compare_models, *options, "--models", "screen@missing")
    assert list(json.loads((workspace / "t.json").read_text())["results"]) == [
        "majority@team", "logreg@team", "screen@missing"]
    out = capsys.readouterr().out
    assert out.count("majority@team {") == 5  # not recomputed by the second call
    assert "| screen@missing |" in out


def test_ensemble_and_adversarial_scripts(workspace, monkeypatch, capsys):
    shared = ("--data", workspace / "data", "--cache", workspace / "cache")
    run(monkeypatch, ensemble_search, *shared, "--candidates", "cat250_s42", "logreg100", "--submit")
    run(monkeypatch, adversarial_validation, *shared, "--team-only", "--top", 20)
    out = capsys.readouterr().out
    assert "Ensemble, nested CV" in out and "Adversarial AUC" in out


def test_nested_scores_ignore_the_scored_fold():
    """A model that is right only on fold 0 must get no weight when fold 0 is scored."""
    y = np.tile([0, 1, 2], 20)
    folds = [(None, np.arange(k * 12, (k + 1) * 12)) for k in range(5)]
    right, flat = np.eye(3)[y] * 0.9 + 0.1 / 3, np.full((60, 3), 1 / 3)
    lucky = np.eye(3)[(y + 1) % 3] * 0.9 + 0.1 / 3
    lucky[:12] = right[:12]
    assert ensemble_search.nested_scores({"lucky": lucky, "flat": flat}, y, folds, 5)[0] == pytest.approx(1 / 3)


def test_compare_submissions(tmp_path, capsys):
    for name, wins in (("a", [1, 1, 1, 0]), ("b", [1, 1, 0, 0])):
        wins = np.array(wins)
        pd.DataFrame({"ID": range(4), "HOME_WINS": wins, "DRAW": 0, "AWAY_WINS": 1 - wins}).to_csv(
            tmp_path / f"{name}.csv", index=False)
    compare_submissions.main([f"{tmp_path}/a.csv=0.5", f"{tmp_path}/b.csv=0.25"])
    assert "disagree on 25.0%" in capsys.readouterr().out


def test_experiment_table_is_up_to_date():
    assert summarize_experiments.OUTPUT.read_text() == summarize_experiments.render()
