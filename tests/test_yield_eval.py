"""Metrics and the evaluation harness for yield models."""

import json

import numpy as np
import pandas as pd
import pytest

from test_yield_data import synthetic
from welldata.yield_eval import (
    brier,
    brier_skill,
    evaluate,
    main,
    reliability_table,
    summarize_results,
)
from welldata.yield_models import MODELS, BaseRate


def test_brier_and_skill_against_a_reference():
    y = np.array([1, 0, 1, 1])
    p = np.array([0.9, 0.2, 0.7, 0.6])
    assert brier(y, p) == pytest.approx((0.01 + 0.04 + 0.09 + 0.16) / 4)
    # A constant 0.75 forecast (the base rate) has Brier 0.1875; skill is relative to it.
    assert brier_skill(y, p, np.full(4, 0.75)) == pytest.approx(1 - 0.075 / 0.1875)


def test_reliability_table_bins_predictions_and_compares_with_outcomes():
    y = np.array([0, 0, 1, 1, 1, 1])
    p = np.array([0.05, 0.15, 0.85, 0.95, 0.9, 0.82])
    table = reliability_table(y, p, bins=10)
    assert table["n"].sum() == 6
    top = table[table["bin_low"] == 0.8].iloc[0]
    assert top["n"] == 2 and top["observed"] == 1.0


def test_base_rate_predicts_the_training_share_everywhere():
    train = pd.DataFrame({"y": [1, 1, 1, 0]})
    model = BaseRate().fit(train)
    assert np.allclose(model.predict_proba(pd.DataFrame({"y": [0, 1]})), 0.75)


def test_evaluate_runs_every_model_on_every_fold_of_every_split():
    data = synthetic()
    results, predictions = evaluate(data, {"base_rate": BaseRate}, ["random", "section", "time"], k=3)
    assert set(results["split"]) == {"random", "section", "time"}
    assert len(results) == 3 + 3 + 1
    assert {"brier", "brier_skill", "log_loss", "auc", "n_train", "n_test", "coordinate_overlap"} <= set(results)
    # Every row is predicted exactly once per model in the random and section splits.
    assert predictions.groupby(["model", "split"]).size()[("base_rate", "random")] == len(data)
    summary = summarize_results(results)
    assert set(summary["model"]) == {"base_rate"} and "brier_mean" in summary


def test_cli_writes_results_and_a_reliability_plot(tmp_path, capsys):
    data = synthetic(n=200)
    out = tmp_path / "yield"
    summary = main(["--splits", "random,section", "--folds", "3", "--out", str(out)], data=data)
    assert (out / "folds.csv").exists() and (out / "summary.json").exists()
    assert (out / "reliability_section.png").exists()
    assert json.loads((out / "summary.json").read_text())["n_wells"] == 200
    assert "base_rate" in capsys.readouterr().out and summary["n_wells"] == 200


def test_only_finished_models_are_registered():
    assert "base_rate" in MODELS


def test_predictions_line_up_with_the_test_rows():
    class Cheat:   # reads the label it should predict; only to check the plumbing
        def fit(self, train):
            return self

        def predict_proba(self, data):
            return data["y"].to_numpy(float)

    results, predictions = evaluate(synthetic(), {"cheat": Cheat}, ["random", "section", "time"], k=3)
    assert (results["brier"] < 1e-9).all() and (results["brier_skill"] > 0.999).all()
    assert (predictions["p"].round() == predictions["y"]).all()
