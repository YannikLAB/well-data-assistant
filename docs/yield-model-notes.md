# Yield model notes

Draft written by Claude at Yannik's request; to be reworked in Yannik's words.

Setup: 81,892 domestic wells with a yield, 76.8% reach 10 gpm. Models: the base rate, the
neighbor share (k = 20 nearest training wells within 5 miles) without shrinkage (m = 0)
and with shrinkage toward the base rate (m = 2). Five folds for the random and section
splits; one time split (train before 2018, test 2018 on). Numbers are Brier skill against
the base rate unless stated, with the spread across folds.

## 1. Random split vs section split

The neighbor share looks about 0.03 better on the random split than on the section split:
+0.308 vs +0.273 without shrinkage, +0.311 vs +0.279 with m = 2. Log loss shows the same
gap. The reason is leakage through location: in the random split, 10.9% of test wells sit
at exactly the same coordinates as a training well, and many more sit in the same section,
so the model is partly looking up an answer it has already seen. The section split keeps
every section on one side, so a test well's nearest training wells are at least a section
away, which is what the assistant faces for a new home site. The section numbers are the
ones to quote; the random split overstates the model.

## 2. Does the neighbor share beat the base rate on the section split?

Yes, clearly. Brier drops from 0.178 to 0.130 (m = 0) and 0.129 (m = 2), a Brier skill of
+0.273 ±0.012 and +0.279 ±0.011: about 27% less squared error than always predicting 77%.
The gain is more than 20 times the spread across folds, so it is not luck of the split.
AUC rises from 0.50 to 0.84, so the model also ranks wells well. Two caveats: m = 2 was
chosen by comparing m = 1, 2, 5 and 10 on these same folds, so its score is slightly
optimistic; and m = 1, 2 and 5 are within 0.003 of each other, well inside the fold
spread, so Brier alone can't pick between them.

## 3. Is each model calibrated?

See `results/yield/reliability_section.png`. The base rate is calibrated by construction
but says nothing local. The unshrunk neighbor share is calibrated above about 0.4 but
overconfident at both ends: wells it gives about 3% reach 10 gpm 26% of the time (538
wells), and wells it gives 97% reach it 95% of the time. The cause is small counts: with
only two or three neighbors in range, shares of exactly 0 or 1 are common, and they are
weak evidence. Shrinking toward the base rate fixes most of this. With m = 2 the weighted
calibration gap falls from 0.022 to 0.009 and log loss from 0.484 to 0.400, while Brier
barely moves, because log loss punishes confident mistakes much harder than Brier does.
Too much shrinkage hurts: with m = 10 the middle of the curve runs 10 points high,
because low-yield areas are real and cluster, and pulling them toward 77% erases that.
Even with m = 2 the lowest bin is off (84 wells predicted at 7%, 32% reach 10 gpm), so a
well whose neighbors all failed still has a real chance; a local rather than statewide
prior might help.

## 4. The time split, and a well drilled next year

Trained on wells before 2018 and tested on 18,141 wells from 2018 on, the neighbor share
holds up: Brier skill +0.307 (m = 0) and +0.313 (m = 2), AUC 0.85, about the same as on
the section split, and m = 2 is best here too. The base rate itself shifts: 75.9% of
earlier wells reach 10 gpm against 79.8% since 2018, partly because reporting changed
(yield is reported for about half of 1970s wells and almost all 2020s wells). So for a
well drilled next year the model's ranking and local signal should carry over, but the
overall level may drift and would be worth rechecking as new records arrive. This is a
single fold with no spread, and new wells are often drilled near old ones, so it is a
reassuring check rather than proof.
