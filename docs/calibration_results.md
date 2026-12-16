# CALIB-1 | Countdown difficulty adjustment

**Development check only. Gate B remains unjudged.** The public Countdown
RL model scored 36.70% on TinyZero and 54.15% on Reasoning Gym. At its
pooled accuracy, the clean explanatory scale predicts a home-minus-away
gap of **−9.44 percentage points**. The observed gap was **−17.45 points**.
The residual was **−8.01 points** (paired item bootstrap 95% interval
**−11.97 to −3.97**). The model did worse on its home generator than
this adjustment predicts. There is no positive adjusted home advantage here.

The strongest clean comparator scored 16.35% overall. The target scored
45.425% (1,817/4,000). Predicting at that level requires substantial
extrapolation. The expected gap depends on how difficulty is modeled.

## Gaps at the target's pooled ability

Units are percentage points. Brackets give 95% intervals. Calculate the
residual inside each paired draw so observed and expected move together.

| Numbers | Observed | Expected, explanatory | Observed − expected |
|---|---:|---:|---:|
| 3 | −13.00 [−17.00, −8.80] | −4.92 [−8.20, −1.95] | −8.08 [−12.80, −3.23] |
| 4 | −21.90 [−25.60, −18.20] | −13.96 [−18.96, −8.80] | −7.94 [−14.03, −1.92] |
| Both | −17.45 [−20.20, −14.65] | −9.44 [−12.51, −6.51] | **−8.01 [−11.97, −3.97]** |

The free-item Rasch sensitivity predicts **−2.72** [−3.67, −1.78] points,
leaving **−14.73** [−17.63, −11.86]. Both adjustments leave a deficit,
with substantial disagreement about its size.

| Generator | Numbers | Items with mixed clean outcomes / 1,000 | Observed RL % | Expected RL %, explanatory | Expected RL %, free Rasch |
|---|---:|---:|---:|---:|---:|
| TinyZero | 3 | 379 | 59.50 | 59.36 | 49.58 |
| TinyZero | 4 | 90 | 13.90 | 22.05 | 38.56 |
| Reasoning Gym | 3 | 440 | 72.50 | 64.28 | 52.04 |
| Reasoning Gym | 4 | 170 | 35.80 | 36.01 | 41.53 |

The similar residuals by size arise differently. At three numbers,
Reasoning Gym accuracy exceeded prediction by about eight points. At four
numbers, TinyZero accuracy fell short by about eight points.

## Clean calibration

| Respondent | Correct / 4,000 | TinyZero % | Reasoning Gym % | Explanatory ability |
|---|---:|---:|---:|---:|
| Qwen 2.5 3B base | 88 | 1.80 | 2.60 | −0.469 |
| Qwen 2.5 3B Instruct | 654 | 14.60 | 18.10 | 1.775 |
| Qwen 2.5 7B Instruct | 202 | 4.20 | 5.90 | 0.407 |
| Mistral 7B Instruct v0.3 | 41 | 0.95 | 1.10 | −1.248 |
| Phi 3.5 Mini Instruct | 217 | 4.45 | 6.40 | 0.485 |
| Qwen 2.5 1.5B Instruct | 55 | 1.00 | 1.75 | −0.950 |

The target ability estimate was 3.411 logits on the explanatory scale.
Both fits converged. All six respondents have successes and failures.
Only 1,079/4,000 items (27.0%) had mixed clean outcomes. All other items
were missed by everyone. Pearson correlation of predicted and free
difficulty was **0.325** [0.300, 0.350] across all items and **0.124**
[0.076, 0.170] among mixed items. Both are below the proposed 0.70
threshold. Six respondents fall short of the eight-model minimum and
these are evaluation items reused for fitting, without independent
validation. This check cannot establish whether the generator features
would suffice with reliable anchors.

The fitted item residual variance was 0.131 logits squared. Moving from
21 to 41 quadrature nodes changed the expected gap by less than 0.01 points.
All 2,000 paired refits converged (seed 29801). In 181 draws the fitted
variance was below 1e−8, indicating boundary uncertainty.

## Data and fit

The screen was sparse. In the archived screen_scores.csv, seven Countdown
checkpoints answered 80 items each. Only 6/80 items had both a success and
a failure. The separate fit and validation expansion did not run. The power
analysis here uses just the 3- and 4-number items, with different coverage
from the original screen. No screen answer enters these estimates.

Each of [TinyZero](../items/countdown_tinyzero_eval_power.jsonl) and
[Reasoning Gym](../items/countdown_reasoning_gym_eval_power.jsonl) contributes
1,000 items per size. Use the same 4,000 IDs for all seven respondents, one
canonical answer each at 1,024 tokens. No other prompt has this panel.
The six designated comparison models supply 24,000 binary responses. They
are provisionally clean with respect to the specific exposure, with related
families and incomplete training histories. The public RL model supplies
4,000 target responses. Its answers and all intermediate checkpoints are
excluded from difficulty estimation.

Fit the [IRT-2 models](irt_calibration.md) with centered clean abilities.
The explanatory fit uses an intercept, size, generator and their interaction,
plus a shared normal item residual. These four fixed terms allow one mean
difficulty per cell. They cannot distinguish puzzles within a cell. The free
Rasch fit instead estimates one penalized difficulty per puzzle. Retain all
extreme items. Their estimates depend heavily on regularization.

For the primary prediction, average the logistic success probability over
the fitted residual distribution in each cell using 21-point Gauss-Hermite
quadrature. For the sensitivity check average logistic probabilities directly
over the free difficulties in that cell. On each scale separately, choose
**one** unpenalized ability so the four equally weighted predicted rates
average to the RL model's observed overall accuracy. This is the score
equation for the free Rasch fit and marginal mean matching for the explanatory
fit. The target can affect this scalar, never the difficulty scale. Fitting
two abilities separately by generator would absorb the contrast of interest.

Subtract expected from observed home-minus-away, with TinyZero always home.
Average size-specific gaps with equal weights. A negative residual means
worse relative performance on TinyZero than the clean scale predicts.
This is a model-based adjustment. There is no matching by deleting hard items.

Resample 1,000 IDs with replacement independently in each of four cells,
retaining every model's response to each sampled ID. Refit both clean scales
and both target abilities in each draw. Intervals are paired percentile
95% intervals conditional on these respondents, prompts and draws. They
exclude training-seed, model-selection and family uncertainty. Sensitivities
and individual cells are descriptive.

## Stability and interpretation

Across all ten distinct three-versus-three respondent splits, the median
correlation of free difficulties was **0.081** (range 0.036 to 0.091).
The IRT-2 seed-42 split gave 0.082. The systematic predictions correlated
at 0.993 (median, range 0.988 to 0.997). Only four distinct predicted values
repeat across the items. Agreement on coarse cell ordering can coexist with
very poor agreement about individual puzzles. Holding out TinyZero or
Reasoning Gym and transferring only intercept and size gave correlations
of 0.343 and 0.299 with joint free estimates. This checks size transfer
within two sizes, without an independent validation bank.

Each row below drops one clean respondent, refits on the remaining five,
then matches the omitted model and the RL target separately. Free stability
compares the five-model and six-model item estimates, which share five
respondents. Held error is the omitted model's observed minus expected gap.
All gaps are in percentage points.

| Omitted | Free stability | Predicted vs free | Held error | RL expected | RL residual |
|---|---:|---:|---:|---:|---:|
| Qwen 3B base | .966 | .307 | -0.15 | -9.29 | -8.16 |
| Qwen 3B Instruct | .723 | .225 | +1.51 | -9.47 | -7.98 |
| Qwen 7B Instruct | .923 | .325 | -0.27 | -9.80 | -7.65 |
| Mistral 7B | .983 | .317 | +0.17 | -9.57 | -7.88 |
| Phi 3.5 Mini | .921 | .296 | -0.45 | -9.32 | -8.13 |
| Qwen 1.5B Instruct | .979 | .309 | -0.35 | -9.18 | -8.27 |

The point estimate changes little on deleting any single respondent.
The free Rasch adjustment is smaller, yielding a larger deficit. With
2,921 all-wrong items, many free difficulties share the same penalized
estimate. This compresses differences between cells. Neither model's
expected gap is directly observed at the target's ability. In particular,
small held errors near the floor provide little reassurance about extrapolation.

Truncation also varies by generator. The RL model truncated 324/2,000
TinyZero answers (16.20%) and 213/2,000 Reasoning Gym answers (10.65%).
Strict accuracy measures the entire response process at this budget.
Differences in format, stopping, item properties, or how ability interacts
with generator can enter the residual. This is **not a causal training
effect**. The target's pooled ability absorbs overall gains and is estimated
from both sides. There is no independent ability measurement here.

## Reproduction

Run `python -B calibration_power.py ../harness-shared/responses <new-scratch-dir>`
from the harness checkout. Inputs are the two countdown generator files ending
in `_eval_power_canonical.jsonl` under each of the seven keys in the script.
The scorer validates identity, coverage, sample, revision and prompt metadata,
then uses [score.py](../score.py) on temporary copies. It leaves the originals
untouched. The earlier parent, base and RL rows agree with the archived
`results/power_cd/scores.csv` on all 12,000 strict scores and parse statuses.

The scratch directory contains input hashes, scores, the original IRT-2
diagnostics, cell and model tables, omitted-model and split correlations,
draws and percentile endpoints. See [calibration_power.py](../calibration_power.py),
[irt.py](../irt.py) and [the fitting conventions](irt_calibration.md).
