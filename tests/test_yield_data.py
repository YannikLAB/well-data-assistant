"""The yield-model dataset and its train/test splits."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from conftest import make_wells, north
from welldata.yield_data import (
    FEATURES,
    build_dataset,
    coordinate_overlap,
    load_domestic_wells,
    random_folds,
    section_folds,
    time_folds,
)


def synthetic(n=300, seed=0) -> pd.DataFrame:
    """A built dataset: wells spread over 60 PLSS sections, years 1980-2025."""
    rng = np.random.default_rng(seed)
    section = rng.integers(0, 60, n)
    return pd.DataFrame({
        "well_id": np.arange(1, n + 1),
        "latitude": 35 + section * 0.01 + rng.normal(0, 0.001, n),
        "longitude": -97 + rng.normal(0, 0.01, n),
        "total_depth_ft": rng.uniform(50, 400, n),
        "year": rng.integers(1980, 2026, n),
        "section_key": [f"{s}-10N-03WI" for s in section],
        "yield_gpm": rng.choice([5.0, 10.0, 20.0], n),
        "y": rng.integers(0, 2, n),
    })


def test_build_dataset_labels_home_wells_and_drops_rows_missing_a_feature():
    wells = make_wells([
        {"well_id": 1, "approx_yield_gpm": 10, "total_depth_ft": 100},
        {"well_id": 2, "approx_yield_gpm": 9.5, "total_depth_ft": 120, "construction_date": dt.date(1999, 1, 1)},
        {"well_id": 3, "approx_yield_gpm": 30, "total_depth_ft": float("nan")},
        {"well_id": 4, "approx_yield_gpm": 30, "total_depth_ft": 90, "use_class": "Irrigation"},
        {"well_id": 5, "approx_yield_gpm": 30, "total_depth_ft": 90, "work_type": "Groundwater Test Hole"},
        {"well_id": 6, "approx_yield_gpm": float("nan"), "total_depth_ft": 90},
        {"well_id": 7, "approx_yield_gpm": 12, "total_depth_ft": 80, "plss_section": None},
    ])
    data = build_dataset(wells)
    assert list(data["well_id"]) == [1, 2, 7]
    assert list(data["y"]) == [1, 0, 1]
    assert list(data["year"]) == [2015, 1999, 2015]
    assert data.loc[0, "section_key"] == "1-12N-03WI"
    assert data.loc[2, "section_key"].startswith("xy:")   # no PLSS: falls back to a ~1 km grid cell
    assert set(FEATURES) <= set(data.columns)


def test_threshold_can_change_for_sensitivity_checks():
    wells = make_wells([{"well_id": 1, "approx_yield_gpm": 8, "total_depth_ft": 100}])
    assert build_dataset(wells, threshold=8)["y"].tolist() == [1]


def test_random_folds_partition_the_rows():
    data = synthetic()
    folds = random_folds(data, k=5, seed=1)
    tests = np.concatenate([f.test for f in folds])
    assert len(folds) == 5 and sorted(tests) == list(range(len(data)))
    for f in folds:
        assert not set(f.train) & set(f.test)


def test_section_folds_keep_each_section_on_one_side():
    data = synthetic()
    for f in section_folds(data, k=5, seed=1):
        train_sections = set(data["section_key"].iloc[f.train])
        test_sections = set(data["section_key"].iloc[f.test])
        assert not train_sections & test_sections
        assert len(f.test) > 0.1 * len(data)


def test_time_fold_trains_on_the_past_and_tests_on_the_future():
    data = synthetic()
    [fold] = time_folds(data, cutoff_year=2015)
    assert data["year"].iloc[fold.train].max() < 2015 <= data["year"].iloc[fold.test].min()


def test_coordinate_overlap_counts_test_wells_sharing_a_location_with_training():
    data = pd.DataFrame({"latitude": [35.0, 35.0, 36.0, 36.5], "longitude": [-97.0, -97.0, -98.0, -98.5]})
    from welldata.yield_data import Fold
    assert coordinate_overlap(data, Fold("f", np.array([0, 2]), np.array([1, 3]))) == pytest.approx(0.5)


@pytest.mark.db
def test_load_domestic_wells_reads_the_modeling_columns(loaded_db):
    wells = load_domestic_wells(loaded_db)
    assert set(wells["well_id"]) == {1, 2, 4}   # home groundwater wells that report a yield
    assert {"latitude", "longitude", "total_depth_ft", "approx_yield_gpm", "construction_date",
            "plss_section", "plss_township", "plss_range"} <= set(wells.columns)
    assert len(build_dataset(wells)) == 3


def test_build_dataset_handles_wells_north_of_center():
    wells = make_wells([{"well_id": 1, "latitude": north(1), "approx_yield_gpm": 10, "total_depth_ft": 100}])
    assert build_dataset(wells)["latitude"].iloc[0] > 35.5
