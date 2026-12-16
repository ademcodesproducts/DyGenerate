# Calibration on simulation and pilot data

From the worktree, with HARNESS_SHARED pointing at the shared directory, run in PowerShell

```powershell
python calibrate.py --simulate --scores "$env:HARNESS_SHARED/results/scores.csv" --out "$env:HARNESS_SHARED/results/irt"
```

Simulation and pilot flags can be used separately. The command never scores responses.
The pilot reader selects eval pilot files and the four provisional Qwen 2.5 base and
instruct comparators across tasks. Matrix construction additionally excludes exposed
and exposed_checkpoint by default. Role names alone cannot establish clean provenance.
Supply only vetted respondents for future calibration. Fit each task and prompt separately.
No production split or seed assignment is defined here.

## Features

The reduced design uses the following columns. Standardize all except the intercept
using fitting items. Apply training transforms to new rows. Check rank on each new grid.

| Column | Tasks | Definition |
|---|---|---|
| intercept | both | 1 |
| size | both | board side or number count |
| home | both | SynLogic or TinyZero indicator |
| home_size | both | size times home |
| level | Futoshiki | binary level |
| home_level | Futoshiki | level times home |
| signs | Futoshiki | SynLogic inequality count, zero on Reasoning Gym |

On these files num_count equals size and Countdown level is constant. Reasoning Gym
difficulty equals 1 + 2 level. SynLogic prefilled count equals 2 size + level − 6.
Separate coefficients for those knobs are unidentified on this grid. Recheck these
relations when changing adapters. Scores, solutions and model outputs are never predictors.

## Estimation and diagnostics

The response matrix holds sample means and binomial weights. Missing cells have zero
weight. Models must link generators through a connected response graph. Ability sums to
zero with discrimination fixed to one. Free item difficulties use joint penalized Newton
updates with the item block eliminated. Explanatory difficulty is X eta plus one Gaussian
residual per item. The product of response likelihoods for that item is integrated with
21-point Gauss–Hermite quadrature. Inverse BFGS compares a zero-variance boundary fit
with an interior fit. All estimated coordinates including residual scale receive a
quadratic penalty equivalent to SD 3. This stabilizes separated rows and columns. All
extremes stay in the output with flags. Estimates at the floor are penalty-sensitive.

Standard errors are approximate inverse penalized curvature. The explanatory prediction
error describes the systematic mean only. Add residual variance to its squared SE for
a new latent item under the model. Boundary uncertainty, dependence across samples,
selection and model-family effects are outside these errors. Numeric curvature failure
marks a fit unconverged. Check alternate quadrature orders for new populations.
Prediction correlations use Pearson r and are null for constants. Split-half divides
respondents and correlates common free difficulties. Transfer refits shared features on
one generator and compares predictions with joint free estimates for the other. It
cannot estimate a held-out generator effect. These are exploratory diagnostics.

Each task/prompt directory contains item_difficulty.csv, model_ability.csv, fit_summary.json
and calibration_report.md. A pilot correlation cannot pass Gate B. A final test requires
at least eight vetted models, fresh validation items and reliable anchors. The threshold
is .70 against free difficulty. Below it, consider a pre-calibrated bank after checking
anchor reliability.

## Recovery design

Simulation-only seeds 31000–31019, 31100–31119 and 31200–31219 govern reference,
random-residual and sparse conditions respectively. Each has 12 fixed respondents,
600 items per generator and 1,200 fresh validation items from the same feature support.
The centered slopes are generator, size and their interaction. The intercept is 0, 0
or 6. Systematic variance is one. Residual SD is 0, 1 or 1. The oracle correlation
for total difficulty is 1/sqrt(1+tau²). Free Rasch recovery uses the fitted items.
The .95 criterion applies to median held-out systematic recovery on the reference
design only. The simulated distribution follows the fitted model. Strong recovery
does not establish validity under other response mechanisms.

simulation.csv gives seed-level diagnostics, coverage.csv gives coefficient bias,
RMSE and interval inclusion, and simulation_report.md summarizes the checks.
For 20 seeds, nominal 95% coverage has a Monte Carlo SE of about .049 and central
binomial reference range 17–20. This coarse check has limited power.
