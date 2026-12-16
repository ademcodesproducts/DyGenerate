# EXP4-0 | Adaptive exam implementation notes

Run `python adaptive.py ../harness-shared/results <scratch-directory>` offline.
The two CSVs contain trial rows and means. Inputs are scores.csv in exp1,
diag_4k and r2. Defaults use seed 29804, 32 replay orders and eight simulation
seeds. Output uses proportions except columns ending in pp. This is an
exploratory replay on existing answers, with a separate simulation.

## What is identifiable

The strict pilot has 8,600 rows, **400 Countdown and 800 Futoshiki items total**,
three and four models respectively. Analyze prompts separately. Drop R1-Distill
only for canonical Futoshiki because it lacks 200 items. Include the three-model
4k Countdown diagnostic and the three-model 4x4 R2 diagnostic separately.
The single training-prompt diagnostic cannot rank models. See [coverage](exp1_results.md).

Use every in-range home item (G1) for the exam bank. Shuffle IDs in each other
generator x size x level cell, reserving 10 for calibration, 20 for the reference
and 20 for testing. No test answer enters calibration or the reference. The proxy
reference pools home beyond range and away, with equal numbers from each cell.
R2 has only away 4x4 as reference. There are no G3 variants or independent,
difficulty-matched G4 items. Each model has just one response per ID.
Calibration uses the two provisional Qwen base/instruct comparators, also ranked
on disjoint items. This is not independent model validation.

Fit irt.fit_lltm to calibration rows. Use size, level, home, home by size and
home by level with an intercept. Standardize using fit rows, dropping constant
and redundant predictors. The tiny fit extrapolates into G1. R2 has no home
fit items and cannot estimate a home offset. The existing [IRT check](irt_calibration.md)
with two provisional anchors cannot judge Gate B. Neither accuracy nor a positive
screen identifies training exposure here.

## Equal-budget policy

Each order uses one shared random priority vector per bank. **Range** draws
uniformly from G1, **full** from the entire remaining bank. **Bank** selects
highest predicted Rasch information at ability zero, breaking ties randomly.
**Adaptive** maximizes information at the current MAP ability (nearest predicted
difficulty). In each cycle of twice the number of regions, visit each available
region once in fixed order then choose freely. Regions cross generator with
in-range or beyond. This ensures coverage but the order matters at low K.
All policies sample without replacement. Evaluate prefixes of 5, 10, 20, 50 and
100. Fixed K disables early stopping.

**Screen** uses exactly the adaptive responses. For each region fit ability
without it and standardize its excess successes by the square root of summed
Bernoulli variances. Drop regions strictly above the 95th percentile of the
maximum residual from 512 parametric null exams with standard normal ability
and the same adaptive procedure at each K. Refit once. These are pointwise
cutoffs across budgets. The standard normal MAP prior handles all-zero outcomes
and supplies the estimate if all regions are removed. This screen tests regional
misfit. No parent DIF test or family-level validation is claimed.

Map every ability to mean predicted reference accuracy via the same logistic
curve at the fitted systematic difficulties. Residual variance is omitted in
this plug-in step. CSVs include mean raw accuracy, raw tau and raw change errors
for comparison. Raw uses every administered answer, even for screen. Change
error equals predicted exposed-minus-parent change minus reference change.
Public pairs are descriptive checkpoint contrasts. MAE averages absolute
change error, in percentage points.

Kendall tau-b uses all respondents and tie correction. Undefined trials are
omitted from tau means and counted via tau_defined. Real reversals count strict
opposite orders among pairs with a two-sided 95% paired bootstrap interval
excluding zero (2,000 draws stratified by reference cell, unadjusted). No eligible
pairs gives a missing rate. Ties never count as reversals. In simulation use
all distinct true-ability pairs, scoring post-exposure ranks. The reference is
known exactly.

## Replay checks

Each method cell below gives mean tau-b / eligible reversal percentage / MAE
in points at K=100. A dash means undefined. The split column counts calibration,
exam and reference IDs. Public respondents share these splits across orders.

| Dataset | Split | Pairs | Range | Full | Bank | Adaptive | Screen |
|---|---|---:|---|---|---|---|---|
| diag_4k/countdown/canonical | 60/220/120 | 3 | 1.00 / 0.00 / 1.36 | 1.00 / 0.00 / 1.85 | 1.00 / 0.00 / 2.85 | 1.00 / 0.00 / 4.26 | 1.00 / 0.00 / 4.26 |
| diag_4k/countdown/native | 60/220/120 | 3 | 1.00 / 0.00 / 3.81 | 1.00 / 0.00 / 3.52 | 1.00 / 0.00 / 1.24 | 1.00 / 0.00 / 1.33 | 1.00 / 0.00 / 1.33 |
| exp1/countdown/canonical | 60/220/120 | 3 | 1.00 / 0.00 / 8.27 | 1.00 / 0.00 / 4.14 | 1.00 / 0.00 / 7.94 | 1.00 / 0.00 / 5.16 | 1.00 / 0.00 / 4.50 |
| exp1/countdown/native | 60/220/120 | 3 | 1.00 / 0.00 / 10.23 | 1.00 / 0.00 / 7.73 | 1.00 / 0.00 / 8.48 | 1.00 / 0.00 / 5.32 | 1.00 / 0.00 / 7.92 |
| exp1/futoshiki/canonical | 140/380/280 | 0 | 0.33 / - / 0.18 | 0.54 / - / 0.56 | 0.87 / - / 0.34 | 0.94 / - / 0.22 | 0.94 / - / 0.22 |
| exp1/futoshiki/native | 140/380/280 | 0 | 0.33 / - / 3.14 | 0.35 / - / 0.62 | 0.35 / - / 0.62 | 0.34 / - / 0.62 | 0.03 / - / 0.82 |
| r2/futoshiki/synlogic | 20/140/40 | 0 | 0.82 / - / 5.33 | 0.86 / - / 2.48 | 0.86 / - / 2.48 | 0.86 / - / 2.36 | -0.68 / - / 2.85 |

No Futoshiki pair clears the reference threshold. Zero estimated reversals
would misstate that absence of information. At K=100 the screen flagged 68.8%
of native Futoshiki respondent-orders and 38.5% of canonical Countdown orders.
The two-anchor calibration, floor and prompt dependence make these unsafe as
exposure labels. Orders reuse answers and cannot estimate new-sample uncertainty.

## Recovery check

Per seed fit a separate LLTM from 24 standard normal respondents on 480 simulated
items, 120 per region. With size coded 0 to 3, difficulty is -1 + .7 size +
.25 home - .1 home x size. The first two sizes are in range. Generate 128 new
standard normal abilities with independent before/after Bernoulli draws, shared
item priorities and no ability change. Add either zero or two logits to G1 only
after exposure. The latter increased expected G1 accuracy by 29.89 points.
Gold is the exact expected accuracy on the remaining three regions, unchanged
by construction. Matched random numbers connect null and planted conditions.

Mean absolute change error in points, then detection of G1 and any-region
false alarms on the unexposed pre-test, in percent.

| K | Range | Full | Bank | Adaptive | Screen | Detection | False alarms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 16.34 | 10.90 | 17.31 | 10.83 | 11.05 | 0.00 | 3.03 |
| 10 | 20.73 | 10.82 | 21.97 | 10.87 | 11.11 | 9.77 | 4.59 |
| 20 | 25.25 | 10.38 | 26.67 | 10.01 | 10.18 | 18.16 | 4.79 |
| 50 | 29.91 | 8.64 | 30.62 | 8.91 | 7.32 | 41.99 | 4.79 |
| 100 | 31.83 | 7.76 | 18.24 | 8.16 | 5.18 | 56.64 | 5.08 |

At 100 items screening reduced mean signed error from +7.03 to +1.31 points.
Rank changes were small (tau .831 to .833, reversals 8.5% to 8.3%). Full random
had tau .837. With zero exposure, screening increased MAE from 4.37 to 4.68
points. It also raised error at K up to 20 with the plant. The benefit appears
in change estimation at larger K under this large, localized effect. A static
bank can concentrate on the affected region. Results depend on the chosen
difficulty grid, correct model specification and one-sided alternative.
Independent respondents, calibration items and repeated real samples remain
necessary to evaluate smaller effects or generalize the simulation.
