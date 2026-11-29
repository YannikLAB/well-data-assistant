"""The yield-model dataset: will a home well reach 10 gpm? Plus the train/test splits.

One row per domestic groundwater well that reports a yield. The label y is 1 when the
driller's approximate yield is at least the threshold (10 gpm by default, the target for a
home well). Features are things known before or at drilling: location, depth and year.
Depth is chosen by the driller, so read its effect as "nearby wells of similar depth",
not as "drill to X ft and you'll get Y".

Three ways to split, because nearby wells share water and records:
- random: plain k-fold. Optimistic: 13% of these wells share exact coordinates with
  another well, so a test well often has a twin in training.
- section: k-fold by PLSS section (about one square mile), so no section is on both sides.
  This is the honest estimate for a new location.
- time: train on wells drilled before the cutoff year, test on later ones. Tests whether
  the model holds up as drilling and reporting change (yield is reported for 53% of 1970s
  wells and 94% of 2020s wells).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TARGET_GPM = 10
FEATURES = ["latitude", "longitude", "total_depth_ft", "year"]

_QUERY = """
SELECT well_id, latitude, longitude, county, total_depth_ft, approx_yield_gpm, construction_date,
       plss_section, plss_township, plss_range, location_method
FROM wells
WHERE work_type = 'Groundwater Well' AND use_class = 'Domestic' AND approx_yield_gpm IS NOT NULL
ORDER BY well_id
"""


def load_domestic_wells(conn) -> pd.DataFrame:
    """Domestic groundwater wells that report a yield, from the database."""
    cur = conn.execute(_QUERY)
    columns = [d.name for d in cur.description]
    return pd.DataFrame(cur.fetchall(), columns=columns)


def _section_key(row) -> str:
    parts = [row["plss_section"], row["plss_township"], row["plss_range"]]
    if all(p is not None and not (isinstance(p, float) and np.isnan(p)) and str(p).strip() for p in parts):
        return "-".join(str(p).strip() for p in parts)
    # No PLSS location: use a grid cell of 0.01 degrees (about 1 km) instead.
    return f"xy:{row['latitude']:.2f},{row['longitude']:.2f}"


def build_dataset(wells: pd.DataFrame, threshold: float = TARGET_GPM) -> pd.DataFrame:
    """Label and tidy the wells. Keeps domestic groundwater wells with a yield and every
    feature; returns well_id, the features, section_key, yield_gpm and y."""
    keep = pd.Series(True, index=wells.index)
    if "work_type" in wells:   # rows from load_domestic_wells are already filtered
        keep &= wells["work_type"] == "Groundwater Well"
    if "use_class" in wells:
        keep &= wells["use_class"] == "Domestic"
    w = wells[keep].copy()
    w["year"] = pd.to_datetime(w["construction_date"], errors="coerce").dt.year
    w["yield_gpm"] = pd.to_numeric(w["approx_yield_gpm"], errors="coerce")
    for col in ("latitude", "longitude", "total_depth_ft"):
        w[col] = pd.to_numeric(w[col], errors="coerce")
    w = w.dropna(subset=FEATURES + ["yield_gpm"])
    w["year"] = w["year"].astype(int)
    w["section_key"] = w.apply(_section_key, axis=1)
    w["y"] = (w["yield_gpm"] >= threshold).astype(int)
    columns = ["well_id", *FEATURES, "section_key", "yield_gpm", "y"]
    return w[columns].sort_values("well_id").reset_index(drop=True)


@dataclass
class Fold:
    name: str
    train: np.ndarray   # row positions
    test: np.ndarray


def random_folds(data: pd.DataFrame, k: int = 5, seed: int = 0) -> list[Fold]:
    order = np.random.default_rng(seed).permutation(len(data))
    parts = np.array_split(order, k)
    return [Fold(f"random-{i + 1}", np.sort(np.concatenate(parts[:i] + parts[i + 1:])), np.sort(part))
            for i, part in enumerate(parts)]


def section_folds(data: pd.DataFrame, k: int = 5, seed: int = 0) -> list[Fold]:
    """k folds with every PLSS section entirely in one fold, balanced by well count."""
    sizes = data["section_key"].value_counts()
    rng = np.random.default_rng(seed)
    groups = sizes.index.to_numpy()[rng.permutation(len(sizes))]
    groups = sorted(groups, key=lambda g: -sizes[g])     # big sections first; ties stay shuffled
    load, fold_of = np.zeros(k), {}
    for g in groups:
        i = int(np.argmin(load))
        fold_of[g] = i
        load[i] += sizes[g]
    assignment = data["section_key"].map(fold_of).to_numpy()
    return [Fold(f"section-{i + 1}", np.flatnonzero(assignment != i), np.flatnonzero(assignment == i))
            for i in range(k)]


def time_folds(data: pd.DataFrame, cutoff_year: int = 2018, **_) -> list[Fold]:
    years = data["year"].to_numpy()
    return [Fold(f"time-{cutoff_year}", np.flatnonzero(years < cutoff_year), np.flatnonzero(years >= cutoff_year))]


SPLITS = {"random": random_folds, "section": section_folds, "time": time_folds}


def coordinate_overlap(data: pd.DataFrame, fold: Fold) -> float:
    """Share of test wells whose exact coordinates also appear in the training wells."""
    train = set(zip(data["latitude"].iloc[fold.train], data["longitude"].iloc[fold.train]))
    test = list(zip(data["latitude"].iloc[fold.test], data["longitude"].iloc[fold.test]))
    return sum(p in train for p in test) / len(test) if test else 0.0
