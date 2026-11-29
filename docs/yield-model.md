# Yield model: will a home well reach 10 gpm?

The assistant will call this model as a tool, so the estimate has to be honest about new
locations and calibrated (when it says 70%, about 70% of such wells should reach 10 gpm).

## What's already built

| File | What it does |
|---|---|
| `src/welldata/yield_data.py` | Loads domestic wells with a yield from the database, labels `y = yield ≥ 10 gpm`, and makes random, PLSS-section and time splits |
| `src/welldata/yield_models.py` | The model interface, a working `BaseRate` model, and stubs for your two models |
| `src/welldata/yield_eval.py` | Fits every registered model on every fold and reports Brier score, Brier skill, log loss, AUC and reliability plots |

Run it:

```bash
.venv/bin/python -m welldata.yield_eval
```

On the full data (Nov 13): 81,892 home wells, 76.8% reach 10 gpm, 23,148 PLSS sections.
The base rate scores Brier 0.178 on the random and section splits and 0.163 on the time
split (wells drilled since 2018). In the random split, 10.9% of test wells share exact
coordinates with a training well; the section split removes that leak.

A model is any object with `fit(train) -> self` and `predict_proba(data) -> array` of
P(y = 1), one per row. `train` and `data` are rows from `build_dataset`: `well_id`,
`latitude`, `longitude`, `total_depth_ft`, `year`, `section_key`, `yield_gpm` and `y`.
Never use `y` or `yield_gpm` inside `predict_proba`; the harness can't stop you, and the
scores would be meaningless. When a model works and has tests, add it to `MODELS`.

## Task 1: neighbor share (yours)

Fill in `NeighborShare` in `yield_models.py`: for each well, find the `k` nearest
training wells within `max_miles`, and predict the share of them that reach 10 gpm. If
none are within `max_miles`, predict the training base rate.

Write the tests first, in `tests/test_yield_models.py`. Three that matter:

1. A well surrounded by training wells that all reach 10 gpm gets 1.0.
2. A well far from every training well gets the training base rate.
3. Changing the test rows' `y` doesn't change the predictions (no peeking).

Hints:

- `sklearn.neighbors.BallTree(np.radians(train[["latitude", "longitude"]]), metric="haversine")`
  finds neighbors on the globe; distances come back in radians, so multiply by 3958.8 for miles.
- `tree.query(points, k=...)` returns distances and row positions, closest first.
- A share from 3 wells is noisy. Once the basic version works, try shrinking toward the
  base rate: `(reaching + m * base_rate) / (count + m)` for some `m` like 5. Compare Brier
  skill with and without it.

Then register it, run the evaluation and look at the reliability plots in `results/yield/`.

## Task 2: logistic regression (yours)

Fill in `make_logistic` so it returns an object with `fit` and `predict_proba`. Start
with a scikit-learn `Pipeline` of `StandardScaler` and `LogisticRegression(max_iter=1000)`
on `FEATURES`, wrapped in a small class that picks the columns and returns
`predict_proba(...)[:, 1]`. Test it like task 1 (shape, range 0 to 1, no peeking).

Expect plain logistic regression on latitude and longitude to do poorly: the yield
pattern isn't a straight line across the state. Two things to try, one at a time:

- `SplineTransformer` on latitude and longitude, so the model can bend.
- The neighbor share as a feature. For the training rows, compute it without the row
  itself and without its own section (otherwise the model learns from a feature that
  already contains the answer). This is the most common leakage bug in spatial models.

## Questions for your write-up

Answer these in a few sentences each in `docs/yield-model-notes.md` (your words; I'll review):

1. How much better does each model look on the random split than on the section split,
   and why?
2. Does the neighbor share beat the base rate on the section split? By how much,
   compared with the spread across folds?
3. Is each model calibrated? Point to the reliability plot.
4. What happens on the time split, and what does that say about using the model for a
   well drilled next year?

After that we compare notes, and the next step is LightGBM.

## Reading

- scikit-learn [Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html),
  the data leakage section.
- scikit-learn [probability calibration](https://scikit-learn.org/stable/modules/calibration.html),
  up to and including calibration curves.
