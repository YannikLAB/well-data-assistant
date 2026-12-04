"""Yield models: the neighbor share."""

import numpy as np
import pandas as pd
import pytest

from welldata.yield_models import NeighborShare

CENTER_LAT, CENTER_LON = 35.5, -97.5


def wells_near_center(y):
    """Training wells within about a third of a mile of the center, one per label in y."""
    offsets = np.linspace(0.001, 0.005, len(y))
    return pd.DataFrame({
        "latitude": CENTER_LAT + offsets,
        "longitude": CENTER_LON - offsets,
        "y": y,
    })


def one_well(lat, lon, y=0):
    return pd.DataFrame({"latitude": [lat], "longitude": [lon], "y": [y]})


def test_well_surrounded_by_wells_that_reach_the_target_gets_one():
    model = NeighborShare(k=3).fit(wells_near_center([1, 1, 1, 1, 1]))
    preds = model.predict_proba(one_well(CENTER_LAT, CENTER_LON))
    assert preds == pytest.approx([1.0])


def test_prediction_is_the_share_of_the_k_nearest():
    # The two nearest wells reach the target, the third doesn't.
    model = NeighborShare(k=3).fit(wells_near_center([1, 1, 0, 0, 0]))
    preds = model.predict_proba(one_well(CENTER_LAT, CENTER_LON))
    assert preds == pytest.approx([2 / 3])


def test_well_far_from_every_training_well_gets_the_base_rate():
    model = NeighborShare(k=3, max_miles=5.0).fit(wells_near_center([1, 1, 1, 0]))
    preds = model.predict_proba(one_well(CENTER_LAT + 1.0, CENTER_LON))   # about 69 miles north
    assert preds == pytest.approx([0.75])


def test_predictions_ignore_the_test_rows_labels():
    model = NeighborShare(k=3).fit(wells_near_center([1, 0, 1, 0, 1]))
    test = pd.concat([one_well(CENTER_LAT, CENTER_LON), one_well(CENTER_LAT + 1.0, CENTER_LON)])
    flipped = test.assign(y=1 - test["y"])
    assert np.array_equal(model.predict_proba(test), model.predict_proba(flipped))
    assert np.array_equal(model.predict_proba(test), model.predict_proba(test.drop(columns="y")))


def wells_far_away(n, y=1):
    """n training wells about 69 miles north of the center, all with label y."""
    offsets = np.linspace(0.001, 0.005, n)
    return pd.DataFrame({"latitude": CENTER_LAT + 1.0 + offsets, "longitude": CENTER_LON - offsets, "y": y})


def test_shrinkage_pulls_a_share_from_few_neighbors_toward_the_base_rate():
    # 3 wells in range, none reach the target; 9 far wells all do, so the base rate is 9/12 = 0.75.
    train = pd.concat([wells_near_center([0, 0, 0]), wells_far_away(9)], ignore_index=True)
    model = NeighborShare(k=3, m=5).fit(train)
    preds = model.predict_proba(one_well(CENTER_LAT, CENTER_LON))
    assert preds == pytest.approx([(0 + 5 * 0.75) / (3 + 5)])


def test_shrinkage_matters_less_with_more_neighbors():
    # 20 wells in range, none reach the target; 60 far wells do, so the base rate is 60/80 = 0.75.
    train = pd.concat([wells_near_center([0] * 20), wells_far_away(60)], ignore_index=True)
    model = NeighborShare(k=20, m=5).fit(train)
    preds = model.predict_proba(one_well(CENTER_LAT, CENTER_LON))
    assert preds == pytest.approx([(0 + 5 * 0.75) / (20 + 5)])


def test_shrinkage_gives_the_base_rate_when_no_neighbor_is_in_range():
    train = pd.concat([wells_near_center([0, 0, 0]), wells_far_away(9)], ignore_index=True)
    model = NeighborShare(k=3, m=5).fit(train)
    preds = model.predict_proba(one_well(CENTER_LAT - 1.0, CENTER_LON))   # 69 miles south of everything
    assert preds == pytest.approx([0.75])


def test_k_larger_than_the_training_set_uses_every_training_well():
    model = NeighborShare(k=20).fit(wells_near_center([1, 0, 1, 1]))
    preds = model.predict_proba(one_well(CENTER_LAT, CENTER_LON))
    assert preds == pytest.approx([0.75])
