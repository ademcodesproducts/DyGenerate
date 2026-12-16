# Final Exp 1 design: power and cost (EVAL-7, 2026-12-15; revised after review EVAL-7)

This file recommends a final design for the Exp 1 runs (jobs C and D in `harness-shared/plans/MODAL_PLAN.md`)
from the pilot responses. The numbers come from `power.py` (`python power.py`), which writes
`results/power_cells.csv`, `power_design.csv`, `power_scenarios.csv` and `power_options.csv`.
It is a plan. Nothing here launches a run: the human decides.

**Data used.** Pilot scores, with 50 puzzles per cell, 1 sample, and both prompt versions:

| Task | Models | Answers per model |
|---|---|---|
| Futoshiki | synlogic-7b (exposed), qwen2.5-7b (parent), qwen2.5-7b-instruct (broad) | 1,600 |
| Countdown | countdown-rl-3b (exposed), qwen2.5-3b-instruct (parent), qwen2.5-3b (base) | 800 |

- The responses were scored with lane/eval at bf6734b (EVAL-6).
- **Missing:** r1-distill-qwen-7b (still running). It is a comparison model, so it changes the cost below but
  not the main conclusion. The Countdown 4,096-token diagnostic is used only in the caveats (cost and truncation).

## Recommendation

| | Futoshiki (7B) | Countdown (3B) |
|---|---|---|
| Cells | in-range only: (4,0), (4,1) | all four: (3,0), (4,0) in range; (5,0), (6,0) beyond |
| Puzzles per cell and generator | 900 | 1,000 |
| Samples per puzzle (k) | 1 | 1 |
| Prompt versions | both | both |
| Answers per model | 7,200 | 16,000 |
| Generation cost, 3 models (measured rate; omissions below) | **about $29** | **about $2.5** |
| r1-distill-qwen-7b (estimated rate) | about $59 | n/a |
| Detectable DiD (80% power, worst prompt and comparison) | 2.9 points | 5.0 points (in range) |
| "Equivalent to zero" reached if the true DiD is 0 | about 80% (746 to 923 puzzles needed) | not targeted (1,800 to 3,100 needed) |

The cheaper Futoshiki option is 600 puzzles per cell:
- about $19, plus $39 for R1-Distill;
- detects 3.5 points;
- reaches "equivalent" about 72% of the time (simulated).

The config default is 150 puzzles per cell, every cell, and k=4:

| Task | Answers per model | Cost | Detects |
|---|---|---|---|
| Futoshiki | 19,200 | about $76 for the three models, plus about $156 for R1-Distill (estimate) | 4.8 to 7.0 points |
| Countdown | 9,600 | about $1.5 | 9 to 13 points |

The recommended design costs well under half the default for Futoshiki and detects smaller effects in both tasks.
The design changes behind this:

1. **One sample per puzzle, more puzzles.** For a fixed number of answers, one sample on each of more puzzles
   never gives a larger standard error than k samples on fewer puzzles (`test_power.py` checks this). Extra
   samples help only through the within-puzzle part of the variance, and that share (rho) is unknown: the pilot
   had k=1, and no 4x4 puzzle was solved under both prompts.
   - If sending k samples in one request is really 1.3x cheaper (MODAL_PLAN section 6, unmeasured), k=4 wins
     only if rho < 0.1.
   - k>1 is still needed if per-puzzle solve rates are wanted for another analysis. The DiD does not need them.
2. **Futoshiki: drop the beyond-range cells.** Every model solves 0 to 2% of puzzles at 5x5 and above (0 or
   1 of 50 per cell), the exposed model included. The headline DiD uses only the in-range cells.
3. **Countdown: keep every cell, and use many puzzles.** Generation is nearly free (0.07 to 0.09 GPU seconds
   per answer), and the exposed model solves 4 to 12% at 5 numbers. The "equivalent" verdict would need 3,000
   puzzles per cell, about $7 for the three models, if the human wants it.

**What the Futoshiki result can and cannot show.**

*The inequality.* The home advantage is the equal-weight mean over the in-range cells of (home - away), as
analyze.py defines it, and every away accuracy is at least 0. So the exposed model's home advantage is at most
its mean in-range home accuracy H, and:

    DiD >= D  requires  H >= D + HA_c

where HA_c is the comparison model's true home advantage.

*At the pilot.*
- H was measured as 6% (canonical) and 9% (native), on 100 puzzles per side, with Wilson 95% upper bounds of
  12.5% and 16.2% (`exposed_home_ci_high` in `power_design.csv`).
- HA_c was measured as +2 to +5 points.
- So a 10-point DiD needs H of about 12 to 15%, and a 20-point DiD about 22 to 25% (`needed_home_did10` and
  `needed_home_did20`).

*So:*
- **A 10-point DiD is unlikely.** It needs SynLogic-7B's true 4x4 accuracy at the top of the pilot's own 95%
  interval, but that is still inside it.
- **A 20-point DiD is very unlikely.** It needs H above both upper bounds.
- At the pilot's point estimates neither is possible, which is why `n_did10` and `n_did20` are empty for
  Futoshiki. The comparison model's home advantage is itself uncertain (about +/-4 points).
- What the design can deliver for sure is a bound: any DiD of 2.9 points or more is detected with 80% power. If
  the true DiD is 0, the 90% interval falls inside +/-3 points about 80% of the time.

## Verdicts: priority and thin information (from the IRT lane's audit)

**Priority, as `analyze.verdict()` applies it now:**
1. `n/a`, if any estimate or bound is missing.
2. `positive` or `negative`, if the 95% interval excludes 0.
3. `equivalent to zero`, if the 90% interval lies inside +/-3 points.
4. `inconclusive` otherwise.

- So when both 2 and 3 hold, the result is reported as `positive` or `negative`, which can make a negligible
  effect read as an exposure effect.
- Both can hold only when 3.6 x SE <= 3 points (SE <= 0.0083).
  - At the recommended sizes, and the pilot's accuracies, the SE is about 0.010 (Futoshiki) and 0.018
    (Countdown), so they cannot both hold there.
  - They can if the final accuracies are lower than the pilot's. With every rate at 1-2% and 900 puzzles per
    cell, the SE is about 0.005 (review EVAL-7). They can also in larger designs or pooled analyses.
- **Proposal for analyze.py (needs a task):**
  - write the two flags as separate columns (`excludes_zero_95`, `within_margin_90`);
  - label the overlap `positive, within +/-3 pts` instead of `positive`;
  - prespecify the 95% test as the primary endpoint and equivalence as secondary.

**Thin information.**
- **The problem.** A cell with 0 of n successes gives a bootstrap with no spread at all. Yet its true accuracy
  could be as high as 1 - 0.05^(1/n): 5.8% at 50 puzzles, as the audit notes. Two all-zero models therefore
  get the interval [0, 0] and the label "equivalent".
- **This already happens in the pilot.** solution_counts.csv (secondary check) reports
  `DiD unique: synlogic-7b vs qwen2.5-7b: +0.0 [+0.0, +0.0] -> equivalent`. It is built from all-zero cells.
- **Simulated with the real bootstrap, 50 puzzles per cell, comparison model all at 0:** an exposed model with
  a true DiD of +4 or +5 points (home 4 to 5%, away 0) is called "equivalent" 6.8% and 3.5% of the time.
- **Proposed rule.** Withhold "equivalent" (report `inconclusive (thin data)`) when any in-range cell of either
  model has 0 or all successes and 1 - 0.05^(1/n) exceeds the margin, that is, fewer than 99 puzzles per cell
  at +/-3 points (`power.zero_cell_bound`).
  - It withholds every pilot-size case above: 0 false "equivalent" verdicts in the simulation.
  - It never binds at the recommended sizes (900 and 1,000 per cell).
  - **It is about twice as strict as needed for a single zero cell.** A cell has weight 1/2 in the home
    advantage (2 in-range cells), so bound / 2 would be enough, which binds below 49 puzzles. I keep the per-cell
    version for two reasons:
    - zero cells line up: when both in-range cells of one side are zero, as in most pilot Futoshiki groups, the
      hidden home advantage reaches the full bound;
    - the per-cell bounds are not simultaneous.
  - Either version binds only at pilot-size data and never at 900 per cell, so the choice does not affect the
    final design.
- **Rejected alternative: "at least 5 successes per model and side".** It never passes for a true 0% side,
  even at 1,800 answers, where 0 successes is very informative.
- **Error rate of the equivalence test at the margin.** Measured with 900 puzzles per cell, the parent at its
  Futoshiki pilot rates and the true DiD exactly +3.0: 5.3% and 5.9% of 1,000 simulated studies (two
  exposed-rate settings; Monte Carlo SE 0.7) are called "equivalent", against a nominal 5%. At +3.5 points: 1.5%.

**Multiplicity.** Each task has 4 DiD tests (2 comparison models x 2 prompts), and analyze.py does not correct
for them. Two options for the human:
- prespecify one primary contrast per task (for example, canonical prompt vs parent, as the audit suggests);
- or apply Holm within each task's 4 tests.

## Measured inputs

**Per-cell accuracy** is in `power_cells.csv`, with a Wilson 95% interval per row.

**The formula against the real bootstrap.**
- `se_pilot` is the formula's standard error for the DiD at the pilot's 50 puzzles per cell.
- `se_bootstrap` is analyze.py's 95% interval half-width divided by 1.96 (from `did.csv`).
- They agree within 11% on all 8 comparisons. The largest gap is native vs broad (.040 vs .036, 10.6% of the
  bootstrap value); the other 7 are within 6%.

| Task, prompt | vs | Exposed home / away | Comparison home / away | DiD pilot | se_pilot | se_bootstrap | n for "equivalent" | Home accuracy needed for DiD 10 / 20 | n for DiD 10 | n for DiD 20 |
|---|---|---|---|---|---|---|---|---|---|---|
| Futoshiki, canonical | parent | .06 / .08 | .04 / .02 | -4 | .043 | .041 | 889 | .12 / .22 | - | - |
| Futoshiki, canonical | broad | .06 / .08 | .05 / .02 | -5 | .044 | .046 | 923 | .13 / .23 | - | - |
| Futoshiki, native | parent | .09 / .03 | .04 / .01 | +3 | .040 | .041 | 751 | .13 / .23 | - | - |
| Futoshiki, native | broad | .09 / .03 | .05 / .00 | +1 | .040 | .036 | 746 | .15 / .25 | - | - |
| Countdown, canonical | base | .45 / .49 | .01 / .00 | -5 | .062 | .061 | 1,804 | .11 / .21 | 124 | 30 |
| Countdown, canonical | parent | .45 / .49 | .15 / .19 | 0 | .079 | .077 | 3,000 | .06 / .16 | 227 | 54 |
| Countdown, native | base | .41 / .66 | .02 / .03 | -24 | .064 | .066 | 1,963 | .09 / .19 | 158 | 36 |
| Countdown, native | parent | .41 / .66 | .14 / .23 | -16 | .081 | .082 | 3,087 | .01 / .11 | 259 | 62 |

- "-" means not possible at the pilot's point estimates: the exposed model's measured in-range home accuracy
  (.06 or .09) is below the accuracy needed. The pilot's 95% upper bounds are .125 (canonical) and .162 (native).
- A DiD is planted with the same shift in every cell. Where one cell cannot carry it (its away accuracy would
  fall below 0), that cell's away accuracy is set to 0 and the rest of the shift goes to the other cells
  (`power.plant_away`). This tests feasibility by the equal-weight mean, as analyze.py defines the home
  advantage.
  - Before the review, the code required every cell to carry the full shift. That marked the two Countdown
    20-point entries vs qwen2.5-3b as not possible; they are 30 and 36 puzzles per cell.
  - No other entry changed.

- "n for equivalent" is the number of puzzles per cell at which, when the true DiD is 0, the whole 90% interval
  lies inside +/-3 points with 80% power (90% per side).
- Checked by simulation with the bootstrap: 0.79 in one case at its n (680), and 0.78 and 0.84 at 900 per cell
  (native prompt, vs parent and broad; review EVAL-7).
- At 1,000 puzzles per cell, a 10-point Countdown DiD is detected with 99% power or more against either comparison
  model.

**Scenarios** for the exposed model's 4x4 home accuracy, from `power_scenarios.csv` (Futoshiki, vs qwen2.5-7b at its
pilot rates; puzzles per cell for 80% power; "-" = not possible at that accuracy, which must be at least 12.5% for
a DiD of 10 and 22.5% for 20, the parent's home advantage averaged over prompts being 2.5 points):

| Exposed home accuracy | rho | k | Detectable DiD at 150/cell | n for DiD 10 | n for DiD 20 |
|---|---|---|---|---|---|
| 10% | any | 1 | 7.8 | - | - |
| 10% | 0.3 | 4 | 6.0 | - | - |
| 20% | any | 1 | 9.9 | 111 | - |
| 20% | 0.3 | 4 | 7.3 | 64 | - |
| 40% | any | 1 | 11.8 | 194 | 43 |
| 40% | 0.3 | 4 | 8.6 | 103 | 24 |

With rho = 1, k=4 gives exactly the k=1 numbers. These rows are per puzzle, not per answer: k=4 costs 4 times
as much per puzzle.

**Cost per answer** is GPU generation seconds from each model's `run_log.jsonl`, at $2.2 per L40S hour:

| Model | Seconds per answer | $ per 1,000 answers |
|---|---|---|
| synlogic-7b | 1.41 | 0.86 |
| qwen2.5-7b-instruct | 2.27 | 1.38 |
| qwen2.5-7b | 2.82 | 1.72 |
| countdown-rl-3b | 0.094 | 0.06 |
| qwen2.5-3b-instruct | 0.092 | 0.06 |
| qwen2.5-3b | 0.066 | 0.04 |
| r1-distill-qwen-7b | not measured: MODAL_PLAN's upper estimate | 8.1 |

These are the same seconds as MODAL_PLAN's "GPU time" (for example 3,624 s for the instruct pilot).

**What the cost figures leave out:**
- **Container start-up and model loading.** These are not in the run logs. There are 4 runs per model (2
  generators x 2 prompts). For Countdown they will exceed generation.
- **Restarted or killed runs.** The seconds of killed partial runs are in no log: the logs cover 1,472 of 1,600
  qwen2.5-7b answers and 1,408 of 1,600 SynLogic-7B answers. The per-answer rate is unaffected, but a final run
  that has to be restarted costs more than the estimate.
- **R1-Distill's real rate.** Its $8.1 per 1,000 answers is MODAL_PLAN's upper estimate, not a measurement. At
  7,200 answers it is about two-thirds of the Futoshiki spend ($58 of $87), so it is the largest uncertainty in
  the budget. Its pilot run will measure it.
- **Answer length by size.** Costs use each model's average over all pilot sizes, but 4x4 answers are 8 to 29%
  shorter (tokens per answer, 4x4 vs all sizes: 0.92 base, 0.86 SynLogic-7B, 0.71 instruct). So the Futoshiki
  in-range costs are somewhat overstated.
- **Batch size.** The SynLogic-7B pilot mixed batch sizes 64 and 200.
- **Countdown at 4,096 tokens.** In the diagnostic, tokens per answer roughly doubled for countdown-rl-3b and
  qwen2.5-3b-instruct. If the final Countdown runs use that budget, their cost roughly doubles: still a few
  dollars.

## Caveats

- **Costs leave out start-up, restarts and R1-Distill's real rate.** See "What the cost figures leave out" above.
- **The pilot accuracies are noisy.** They come from 50 puzzles per cell, so the exposed model's 4x4 accuracy
  could be anywhere from about 3% to 20%. The scenario table covers that range.
- **The formula leaves out pairing.** It ignores the correlation between models on the same puzzle, which is
  conservative. Against the real bootstrap on simulated data, the formula's SE agreed within about 2% and its
  power within 3 points.
- **The 95% test near the floor.** Its false-positive rate was measured with 1,000 simulated null studies per
  setting (Monte Carlo SE 0.6 to 0.7 points):

  | Setting | 50 per cell | 200 | 600 | 900 |
  |---|---|---|---|---|
  | Parent at its Futoshiki pilot rates (one 0% cell), exposed home 6% and away 3.5% | 4.2% | 5.4% | 5.5% | 4.4% |
  | Every cell at 2% for both models | 5.0% | | | 4.3% |

  So it is close to the nominal 5%. My earlier "6 to 8%" came from 300 to 500 simulations (Monte Carlo SE 1 to
  1.5 points) and is withdrawn.
- **Countdown's home generator is harder for every model.** TinyZero items have lower accuracy and more
  truncation than reasoning_gym's, for the parent too. The DiD removes a shared difference only if it is
  additive (the audit's Rasch point). countdown-rl-3b and qwen2.5-3b-instruct truncate 20 to 32% of answers at
  1,024 tokens, and still 15 to 26% at 4,096. In the diagnostic, the truncated answers are almost all repetition
  loops.
- **Item supply and seeds (for GEN-6).**
  - The design needs 900 (Futoshiki) and 1,000 (Countdown) distinct puzzles per cell and generator, after the
    training-data filter in make_items. Whether the Futoshiki generators can produce that many distinct 4x4
    puzzles at each level is not checked here.
  - The audit found that the pilot's home and away item files share seeds (97 Futoshiki, 87 Countdown). If the
    generators draw from the same random stream, independent seed ranges per generator would rule out shared
    randomness.
