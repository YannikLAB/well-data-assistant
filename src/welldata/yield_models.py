"""Yield models. Each has fit(train) -> self and predict_proba(data) -> P(y = 1) per row.

`train` and `data` are rows of the dataset from welldata.yield_data.build_dataset, so a
model can use any of FEATURES and, in fit, the label y. Never look at y in predict_proba.

Register a model in MODELS once it works and has tests; the evaluation runs everything
registered. See docs/yield-model.md for the tasks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class BaseRate:
    """Predicts the training share of wells that reach the target, for every well.
    Every other model has to beat this; Brier skill is measured against it."""

    def fit(self, train: pd.DataFrame) -> "BaseRate":
        self.p_ = float(train["y"].mean())
        return self

    def predict_proba(self, data: pd.DataFrame) -> np.ndarray:
        return np.full(len(data), self.p_)


class NeighborShare:
    """YOUR TURN (task 1): the share of the k nearest training wells, within max_miles,
    that reach the target. Fall back to the training base rate when no training well is
    within max_miles. See docs/yield-model.md."""

    def __init__(self, k: int = 20, max_miles: float = 5.0):
        self.k = k
        self.max_miles = max_miles

    def fit(self, train: pd.DataFrame) -> "NeighborShare":
        raise NotImplementedError("Task 1 in docs/yield-model.md")

    def predict_proba(self, data: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError("Task 1 in docs/yield-model.md")


def make_logistic():
    """YOUR TURN (task 2): a logistic regression on FEATURES, as an object with fit and
    predict_proba like the classes above. See docs/yield-model.md."""
    raise NotImplementedError("Task 2 in docs/yield-model.md")


# name -> a function that returns a new, unfitted model
MODELS = {
    "base_rate": BaseRate,
    # "neighbor_share": NeighborShare,   # add after task 1
    # "logistic": make_logistic,         # add after task 2
}
