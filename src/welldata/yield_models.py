"""Yield models. Each has fit(train) -> self and predict_proba(data) -> P(y = 1) per row.

`train` and `data` are rows of the dataset from welldata.yield_data.build_dataset, so a
model can use any of FEATURES and, in fit, the label y. Never look at y in predict_proba.

Register a model in MODELS once it works and has tests; the evaluation runs everything
registered. See docs/yield-model.md for the tasks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree


class BaseRate:
    """Predicts the training share of wells that reach the target, for every well.
    Every other model has to beat this; Brier skill is measured against it."""

    def fit(self, train: pd.DataFrame) -> "BaseRate":
        self.p_ = float(train["y"].mean())
        return self

    def predict_proba(self, data: pd.DataFrame) -> np.ndarray:
        return np.full(len(data), self.p_)


EARTH_RADIUS_MILES = 3958.8


def _radians(data: pd.DataFrame) -> np.ndarray:
    return np.radians(data[["latitude", "longitude"]].to_numpy(dtype=float))


class NeighborShare:
    """The share of the k nearest training wells, within max_miles, that reach the
    target. Falls back to the training base rate when no training well is within
    max_miles."""

    def __init__(self, k: int = 20, max_miles: float = 5.0, m: float = 0.0):
        self.k = k
        self.max_miles = max_miles
        self.m = m

    def fit(self, train: pd.DataFrame) -> "NeighborShare":
        self.tree_ = BallTree(_radians(train), metric="haversine")
        self.y_ = train["y"].to_numpy()
        self.base_rate_ = float(self.y_.mean())
        return self

    def predict_proba(self, data: pd.DataFrame) -> np.ndarray:
        k = min(self.k, len(self.y_))
        dist, idx = self.tree_.query(_radians(data), k=k)
        within = dist * EARTH_RADIUS_MILES <= self.max_miles
        count = within.sum(axis=1)
        reaching = (self.y_[idx] * within).sum(axis=1)
        share = (reaching + self.m * self.base_rate_) / np.maximum(count + self.m, 1)
        return np.where(count > 0, share, self.base_rate_)


def make_logistic():
    """YOUR TURN (task 2): a logistic regression on FEATURES, as an object with fit and
    predict_proba like the classes above. See docs/yield-model.md."""
    raise NotImplementedError("Task 2 in docs/yield-model.md")


# name -> a function that returns a new, unfitted model
MODELS = {
    "base_rate": BaseRate,
    "neighbor_share": NeighborShare,
    "neighbor_share_m2": lambda: NeighborShare(m=2),   # best of m = 1, 2, 5, 10 on the dev folds
    # "logistic": make_logistic,         # add after task 2
}
