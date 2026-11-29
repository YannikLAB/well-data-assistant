"""Evaluate yield models on random, PLSS-section and time splits.

Usage: python -m welldata.yield_eval [--models base_rate,neighbor_share] [--splits random,section,time]
                                     [--folds 5] [--threshold 10] [--cutoff-year 2018] [--out results/yield]

For every model, split and fold it fits on the training rows and scores the test rows:
- Brier score: mean squared error of the probability (lower is better).
- Brier skill: 1 - Brier / Brier of predicting the training base rate. Above 0 means the
  model beats the base rate; this is the number to compare.
- Log loss and AUC, for reference.
- Coordinate overlap: share of test wells with a twin location in training (the leak the
  section split removes).
Writes folds.csv (one row per model, split and fold), reliability_<split>.csv/.png (pooled
test predictions, binned) and summary.json to --out.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from welldata import config
from welldata.yield_data import SPLITS, TARGET_GPM, build_dataset, coordinate_overlap, load_domestic_wells
from welldata.yield_models import MODELS

EPS = 1e-6


def brier(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean((p - y) ** 2))


def brier_skill(y, p, p_ref) -> float:
    ref = brier(y, p_ref)
    return 1 - brier(y, p) / ref if ref > 0 else float("nan")


def reliability_table(y, p, bins: int = 10) -> pd.DataFrame:
    """Predictions grouped into equal-width bins: how many, mean prediction, observed share."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    rows = []
    for i in range(bins):
        mask = which == i
        rows.append({"bin_low": round(edges[i], 4), "bin_high": round(edges[i + 1], 4), "n": int(mask.sum()),
                     "mean_pred": float(p[mask].mean()) if mask.any() else np.nan,
                     "observed": float(y[mask].mean()) if mask.any() else np.nan})
    return pd.DataFrame(rows)


def evaluate(data: pd.DataFrame, models: dict, splits: list[str], k: int = 5, seed: int = 0,
             cutoff_year: int = 2018) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit and score every model on every fold. Returns per-fold results and test predictions."""
    results, predictions = [], []
    for split in splits:
        folds = (SPLITS[split](data, cutoff_year=cutoff_year) if split == "time"
                 else SPLITS[split](data, k=k, seed=seed))
        for fold in folds:
            train, test = data.iloc[fold.train], data.iloc[fold.test]
            y = test["y"].to_numpy()
            reference = np.full(len(test), train["y"].mean())
            overlap = coordinate_overlap(data, fold)
            for name, factory in models.items():
                p = np.clip(np.asarray(factory().fit(train).predict_proba(test), float), EPS, 1 - EPS)
                if p.shape != (len(test),):
                    raise ValueError(f"{name}.predict_proba returned shape {p.shape}, expected ({len(test)},)")
                results.append({
                    "model": name, "split": split, "fold": fold.name, "n_train": len(train), "n_test": len(test),
                    "test_base_rate": float(y.mean()), "brier": brier(y, p), "brier_skill": brier_skill(y, p, reference),
                    "log_loss": float(log_loss(y, p, labels=[0, 1])),
                    "auc": float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else np.nan,
                    "coordinate_overlap": overlap})
                predictions.append(pd.DataFrame({"model": name, "split": split, "fold": fold.name,
                                                 "well_id": test["well_id"].to_numpy(), "y": y, "p": p}))
    return pd.DataFrame(results), pd.concat(predictions, ignore_index=True)


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and spread across folds for each model and split."""
    g = results.groupby(["model", "split"], sort=False)
    return g.agg(folds=("fold", "count"), n_test=("n_test", "sum"),
                 brier_mean=("brier", "mean"), brier_sd=("brier", "std"),
                 brier_skill_mean=("brier_skill", "mean"), brier_skill_sd=("brier_skill", "std"),
                 log_loss_mean=("log_loss", "mean"), auc_mean=("auc", "mean"),
                 coordinate_overlap=("coordinate_overlap", "mean")).reset_index()


def _plot_reliability(tables: dict[str, pd.DataFrame], split: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color="0.7", linestyle="--", label="perfectly calibrated")
    for name, table in tables.items():
        t = table[table["n"] > 0]
        ax.plot(t["mean_pred"], t["observed"], marker="o", label=name)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted P(yield ≥ target)")
    ax.set_ylabel("Observed share")
    ax.set_title(f"Reliability, {split} split")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None, data: pd.DataFrame | None = None) -> dict:
    config.load_env_file()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--splits", default="random,section,time")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=TARGET_GPM)
    parser.add_argument("--cutoff-year", type=int, default=2018)
    parser.add_argument("--out", type=Path, default=Path("results/yield"))
    args = parser.parse_args(argv)

    if data is None:
        import psycopg

        with psycopg.connect(config.database_url()) as conn:
            data = build_dataset(load_domestic_wells(conn), args.threshold)
    models = {name: MODELS[name] for name in args.models.split(",")}
    splits = args.splits.split(",")
    print(f"{len(data):,} home wells with a yield; {data['y'].mean():.1%} reach {args.threshold:g} gpm; "
          f"{data['section_key'].nunique():,} sections; drilled {data['year'].min()}-{data['year'].max()}")

    results, predictions = evaluate(data, models, splits, args.folds, args.seed, args.cutoff_year)
    summary = summarize_results(results)

    args.out.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out / "folds.csv", index=False)
    for split in splits:
        tables = {name: reliability_table(g["y"], g["p"])
                  for name, g in predictions[predictions["split"] == split].groupby("model", sort=False)}
        pd.concat([t.assign(model=name) for name, t in tables.items()]).to_csv(
            args.out / f"reliability_{split}.csv", index=False)
        _plot_reliability(tables, split, args.out / f"reliability_{split}.png")

    print(f"\n{'model':16} {'split':8} {'Brier':>14} {'Brier skill':>16} {'log loss':>9} {'AUC':>6} {'twins':>6}")
    for r in summary.itertuples():
        sd = lambda v: "" if pd.isna(v) else f" ±{v:.3f}"  # noqa: E731
        print(f"{r.model:16} {r.split:8} {r.brier_mean:8.4f}{sd(r.brier_sd):>6} {r.brier_skill_mean:+9.3f}{sd(r.brier_skill_sd):>7}"
              f" {r.log_loss_mean:9.4f} {r.auc_mean:6.3f} {r.coordinate_overlap:6.1%}")
    print("(± is the spread across folds; twins = test wells sharing exact coordinates with a training well)")
    print(f"Results in {args.out}/")

    out = {"n_wells": int(len(data)), "share_reaching_target": float(data["y"].mean()),
           "threshold_gpm": args.threshold, "cutoff_year": args.cutoff_year, "folds": args.folds,
           "summary": json.loads(summary.to_json(orient="records"))}
    (args.out / "summary.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
