# Truncation bias analysis (EVAL-9, 2026-12-15; review fixes 2026-12-16)

**The question.** Does counting answers cut off at the token limit as wrong bias home advantage and DiD? The
human questioned the assumption that 15-26% truncation is harmless.

**How this file was made.**
- The numbers come from `truncation.py` (`python truncation.py`), with tables in `results/truncation/`:
  - `pilot/` and `diag_4k/`, each with `rates_by_side`, `rates_by_cell`, `home_advantage_treatments`,
    `did_treatments`, `rates_by_property`, `logit_home` and `loops`;
  - `budget_followup.csv`, which links the two runs.
- The pilot (1,024 tokens for Countdown) and the -4k diagnostic (4,096 tokens, the same items, the same three
  3B models) are analysed separately.
- All rates and effects are over the in-range cells, as in the main analysis. Intervals are 95%: Wilson for
  rates, and the paired item bootstrap of analyze.py (2,000 reps, seed 0) for differences.
- **Not included:** r1-distill-qwen-7b (still running).

## Answer in short

- **Truncation is not neutral for the exposed Countdown model.** With the native prompt, countdown-rl-3b
  truncates 23% of in-range home answers against 4% away (95% intervals 16-32% and 2-10%). Its home minus away
  truncation gap is +19 points [+10, +28], and +13 [+4, +22] at 4,096 tokens.
  - No other model has a gap that excludes 0, except SynLogic-7B native, +2 [0, +5].
  - With the canonical prompt, the RL model's gap is +5 [-3, +13].
- **The truncated answers are almost never solved with more tokens.**
  - The -4k run solved 10 of the pilot's 167 truncated in-range answers (6%).
  - On the native home side it solved 0 of 23 (RL model) and 0 of 28 (parent). Those 4k answers are exact
    continuations of the pilot answers: the TinyZero native file was regenerated identically. 44 of the 51 hit
    the limit again and the other 7 finished wrong.
  - The pooled 6% mixes those continuations with fresh samples: in the other files the 4k answer is mostly a new
    answer to the same item, not the same answer given more room.
  - So "truncated = wrong" is close to the truth on the native home side, where the gap is (0 of 51 exact
    continuations, Wilson upper bound 7%). Over all in-range answers, 0 of 70 exact continuations and 10 of
    97 fresh samples were solved (`budget_followup.csv`, column `kind`).
- **The native DiD vs the base model holds under every treatment except the worst-case bounds.**
- **The native DiD vs the parent does not hold.** It is negative only in the main treatment. It is
  inconclusive when truncated answers are dropped (-8), when they take their 4,096-token outcome (-14
  [-29, +2]) and under the bounds. Its significance is lost at a common solve rate of exactly r = 0.06, the
  pooled measured rate: a knife-edge, so the robust statement is the instability across treatments.
- **Part of the RL model's home truncation gap goes with items that have few solutions, which TinyZero produces
  more often.** TinyZero's in-range 4-number items have a median of 5 distinct solutions against 25 for
  Reasoning Gym's, and 36% against 4% have two or fewer. The RL model truncates more on items with few
  solutions. This is a property of the home generator's puzzles, so it is part of "home vs away": a mechanism,
  not a separate confound.

## 1. Truncation rates (in range, 100 answers per model, prompt and side)

| Model | Prompt | Pilot home | Pilot away | 4k home | 4k away |
|---|---|---|---|---|---|
| countdown-rl-3b | canonical | 14% [9, 22] | 9% [5, 16] | 13% [8, 21] | 7% [3, 14] |
| countdown-rl-3b | native | **23% [16, 32]** | **4% [2, 10]** | **19% [13, 28]** | **6% [3, 13]** |
| qwen2.5-3b-instruct | canonical | 24% [17, 33] | 29% [21, 39] | 25% [18, 34] | 26% [18, 35] |
| qwen2.5-3b-instruct | native | 28% [20, 38] | 22% [15, 31] | 25% [18, 34] | 17% [11, 26] |
| qwen2.5-3b | canonical | 1% [0, 5] | 3% [1, 9] | 0% [0, 4] | 3% [1, 9] |
| qwen2.5-3b | native | 5% [2, 11] | 5% [2, 11] | 5% [2, 11] | 5% [2, 11] |
| synlogic-7b | canonical / native | 2% / 2% | 6% / 0% | | |
| qwen2.5-7b | canonical / native | 6% / 8% | 7% / 6% | | |
| qwen2.5-7b-instruct | canonical / native | 0% / 0% | 3% / 1% | | |

Per-cell rates are in `rates_by_cell.csv`; beyond-range cells are in `rates_by_side.csv`.

**Home minus away truncation gap** (equal-weight over in-range cells, like the home advantage; paired by cell;
bootstrap 95%):

| Model | Canonical, pilot | Native, pilot | Canonical, 4k | Native, 4k |
|---|---|---|---|---|
| countdown-rl-3b | +5 [-3, +13] | **+19 [+10, +28]** | +6 [-2, +13] | **+13 [+4, +22]** |
| qwen2.5-3b-instruct | -5 [-17, +7] | +6 [-6, +19] | -1 [-13, +11] | +8 [-3, +19] |
| qwen2.5-3b | -2 [-6, +2] | 0 [-6, +6] | -3 [-7, 0] | 0 [-6, +6] |

- Futoshiki gaps are all within +/-4 points.
- Only SynLogic-7B native excludes 0, narrowly: +2 [0, +5], from 2 truncations against 0.
- The exposed model's gap minus the comparison's gap (the `trunc_gap` columns of `did_treatments.csv`) is
  +19 [+9, +30] vs base and +13 [-3, +28] vs parent (pilot, native).

## 2. Home advantage and DiD under four treatments (Countdown, in range)

The four treatments:
- **(a)** Truncated = wrong: the main analysis.
- **(b) Bounds.** Truncated answers are unknown. The low end counts them all wrong and the high end all right
  (Manski-style). The 95% interval runs from the 2.5% point of the low end to the 97.5% point of the high end.
- **(c) Completed only.** Truncated answers are dropped. This conditions on finishing, so it selects outcomes:
  a model that truncates on hard items looks better.
- **(d) 4x budget.** Pilot only: each truncated answer takes the -4k run's outcome on the same item, prompt and
  sample (0 if truncated again).

**DiD of countdown-rl-3b, pilot** (points):

| Prompt | vs | (a) | (b) bounds [95%] | (c) completed only | (d) 4x budget | r* | r at which significance is lost |
|---|---|---|---|---|---|---|---|
| canonical | base | -5 [-17, +8] | -15 to +12 [-28, +26] | -5 [-19, +9] | -4 [-16, +9] | 0.71 | - |
| canonical | parent | 0 [-16, +16] | -33 to +43 [-51, +59] | +4 [-15, +21] | -1 [-17, +15] | - | - |
| native | base | **-24 [-36, -11]** | -33 to +4 [-46, +18] | **-17 [-30, -2.5]** | **-23 [-35, -10]** | 1.26 | 0.58 |
| native | parent | **-16 [-31, -1]** | -48 to +29 [-64, +46] | -8 [-26, +10] | -14 [-29, +2] | 1.23 | **0.06** |

**The (a) column and analyze.py (added in EVAL-10).** The intervals above come from `truncation.py`'s own item
draws. The main analysis (`did.csv`, analyze.py's draws, the same 2,000 reps) gives the same points but
slightly different intervals:
- Pilot native vs parent: -16 [-32, 0], so **inconclusive**: the upper bound is exactly 0 (-3e-18 before
  rounding). So the vs-parent DiD sits on the significance boundary even under the primary rule, and the
  "flips" for it in section 3 are flips from a boundary case.
- Pilot native vs base: -24 [-37, -11], negative, as above. At 4k, vs base: -18 [-30, -5], and significance
  is lost at r = 0.414. Pilot vs base: lost at r = 0.571. Both are exact crossings (EVAL-10 review fix); the
  tables above give the first 0.01 grid step at or after the crossing (0.45 and 0.58).
- Since EVAL-10, `did.csv` and `exp1_summary.md` carry these checks with the main draws: see section 6.

**DiD, -4k diagnostic:**

| Prompt | vs | (a) | (b) bounds [95%] | (c) completed only | r* | r at which significance is lost |
|---|---|---|---|---|---|---|
| canonical | base | -4 [-16, +8] | -11 to +12 [-24, +26] | -3 [-16, +11] | 0.44 | - |
| canonical | parent | +3 [-12, +17] | -29 to +42 [-46, +59] | +7 [-11, +23] | - | - |
| native | base | **-18 [-31, -6]** | -29 to +6 [-42, +20] | **-14 [-27, -1]** | 1.39 | 0.45 |
| native | parent | -7 [-22, +9] | -38 to +29 [-54, +47] | -3 [-20, +16] | 1.40 | - |

**The r sensitivity.**
- If every unknown answer (truncated and not already correct) were right with probability r, the DiD would be
  exactly DiD(a) + r x (the exposed model's home minus away unknown gap - the comparison's). In this data no
  truncated answer is correct, so the unknown gap equals the truncation gap, but the formula uses the former.
- **r\*** is the rate that brings the DiD to 0. A value above 1 means no common rate can.
- The last column is the smallest r (in steps of 0.01) at which the 95% interval reaches 0. Vs the parent it is
  0.06, exactly the measured pooled rate: a knife-edge, not a clear flip.
- The **measured** rate, from the -4k run, is 6% pooled (10 of 167). It mixes exact continuations (the TinyZero
  native files and a few answers elsewhere: 0 of 70 solved) with fresh samples (10 of 97). Its parts:

| Model | Side | Solved at 4k | Truncated again at 4k |
|---|---|---|---|
| countdown-rl-3b | native, home | 0 of 23 (Wilson upper 14%) | 19 |
| qwen2.5-3b-instruct | native, home | 0 of 28 (upper 12%) | 25 |
| qwen2.5-3b-instruct | canonical, home | 4 of 24 | |
| qwen2.5-3b-instruct | away | 2 of 29 and 2 of 22 | |

(`budget_followup.csv`, which also splits continuations from fresh samples.)

**Home advantage by model** (`home_advantage_treatments.csv`):
- countdown-rl-3b, native: -25 (a), -18 (c), -25 (d); bounds -29 to -2.
- The parent, native: -9 (a), -10 (c), -11 (d).
- The base model's home advantage is within +/-2 under (a), (c) and (d).

## 3. Conclusions that flip

| Conclusion under (a) | Under (b) bounds | Under (c) | Under (d) | Under measured r (6%) |
|---|---|---|---|---|
| Pilot native DiD vs base negative (-24) | **flips**: sign not identified | holds (-17) | holds (-23) | holds (lost only at r >= 0.58) |
| Pilot native DiD vs parent negative (-16; inconclusive with analyze.py's draws, see section 2) | **flips** | **flips** (-8, inconclusive) | **flips** (-14 [-29, +2]) | knife-edge (lost at exactly r = 0.06) |
| 4k native DiD vs base negative (-18) | **flips** | holds (-14) | n/a | holds (lost only at r >= 0.45) |

- No other DiD is significant under (a), so nothing else can flip.
- The bounds flip every significant DiD: with 15 to 30% of answers unknown, they are 25 to 75 points wide.
  They show what the data alone cannot rule out, not what is likely.
- The measured continuation outcomes (0 of 51 solved on the native home side) make the high end of the bounds
  implausible.
- Futoshiki: no DiD is significant under any treatment, and truncation is 0 to 8%.

**Reading.**
- The native-prompt home disadvantage of countdown-rl-3b relative to the base model survives every treatment
  except the logical worst case, and both token budgets.
- Relative to its parent it does not survive. The pilot result (-16) depended on truncated answers counting as
  wrong. With the 4x budget or with them dropped it is inconclusive, and a 6% solve rate puts it exactly at the
  edge. At 4,096 tokens it is -7 [-22, +9].
- This matches the EVAL-7 and diagnostic finding that the parent also does worse on TinyZero items.

## 4. Truncation and item properties (Countdown)

**The items differ by generator** (in-range items; `rates_by_property.csv`, property `items_by_generator`):

| Generator | Numbers | Median target | Median distinct solutions | <= 2 solutions | Median derivations | <= 2 derivations |
|---|---|---|---|---|---|---|
| reasoning_gym | 3 | 47.5 | 5 | 8% | 5 | 6% |
| reasoning_gym | 4 | 55.5 | 25 | 4% | 39 | 4% |
| tinyzero | 3 | 46 | 5 | 20% | 5 | 14% |
| tinyzero | 4 | 57 | 5 | **36%** | 7 | **30%** |

- **Distinct solutions** (`truncation.countdown_distinct_solutions`): the expressions that reach the target
  with all numbers used once, counted modulo commutativity and associativity of + and *. So (a+b)+c, a+(b+c)
  and c+(b+a) are one solution.
- **Derivations** (`truncation.countdown_derivations`): the sequences of pairwise steps (+ - * /, exact
  fractions) that reach the target. They over-count: associativity and the order of independent steps each add
  sequences. For example, [1, 2, 3] -> 6 has 11 derivations but 7 distinct solutions. Sum-only solutions get the
  most re-orderings, so derivations inflate Reasoning Gym's items more ("39 vs 7" overstates "25 vs 5").
- The two counts rank items almost identically: Spearman 0.96 over the 200 in-range items with 3 or 4 numbers,
  and 0.93 to 1.00 within each generator and size. Both are in `rates_by_property.csv`.
- TinyZero's 4-number items have far fewer solutions. The targets are similar.

**Logistic regression of truncation** on side, with and without item properties (in-range items, per model and
prompt; `logit_home.csv`):

| Model, prompt, run | Events | Home, side only | Home, adj. derivations | Log derivations | Home, adj. distinct | Log distinct |
|---|---|---|---|---|---|---|
| countdown-rl-3b, native, pilot | 27 | 1.97 (SE 0.56) | 1.61 (0.62) | -0.53 (0.25) | 1.65 (0.62) | -0.53 (0.27) |
| countdown-rl-3b, native, 4k | 25 | 1.30 (0.49) | 0.88 (0.55) | -0.55 (0.26) | 0.88 (0.55) | -0.60 (0.28) |
| countdown-rl-3b, canonical, pilot | 23 | 0.50 (0.45) | -0.03 (0.57) | -0.54 (0.25) | -0.02 (0.57) | -0.58 (0.28) |
| qwen2.5-3b-instruct, native, pilot | 50 | 0.32 (0.33) | 0.19 (0.37) | -0.18 (0.20) | 0.16 (0.37) | -0.24 (0.22) |

- "Adjusted" adds: 4 numbers, log target, and log(1 + derivations) or log(1 + distinct solutions). The two
  versions agree closely.
- The 4k canonical adjusted fits for countdown-rl-3b have separation: 0 truncations at 3 numbers. They are
  flagged in the table and not used.
- For the RL model, fewer solutions go with more truncation: about -0.5 log-odds per log unit, about 2 SE.
- **The adjustment changes point estimates; the change itself is not significant.** The native home
  coefficient moves from 1.97 to 1.61 (pilot) and from 1.30 to 0.88 (4k), changes of 0.36 to 0.42 against SEs
  of about 0.6. The adjusted pilot coefficient still excludes 0; the adjusted 4k one does not.
- **The adjustment describes a mechanism, not a correction.** Few solutions is a property of the home
  generator's items, so adjusting for it removes part of what "home" means here. It says how the home
  truncation gap arises, not that the gap is spurious.
- **Small samples.** The RL model's adjusted fits have 23 to 27 events for 5 parameters (about 5 events per
  parameter, `events_per_parameter` in the table). Maximum-likelihood logits are biased away from 0 at this
  size; a Firth (penalized) or exact logistic fit would be safer. Read the coefficients as rough.
- For the parent and base models, truncation shows no clear relation to side or to the item properties.

**What truncated answers look like** (from the -4k diagnostic; `loops.csv`):
- They are almost all repetition loops: 118 of 118 RL, 188 of 205 parent and 22 of 29 base answers
  (all Countdown files, in and beyond range).
- **The loop definition** (`truncation.is_loop`): the 40 characters that end 160 characters before the end of
  the answer recur 5 or more times in the whole answer, and are not blank. A different detector gives slightly
  different counts: the reviewer's gave 118, 203 and 23. At 1,024 tokens the same detector finds fewer loops
  (41 of 162, 74 of 236, 10 of 27), because a short answer has less room to repeat.
- The RL model repeats one candidate expression verbatim.
- The parent cycles through new closed `<answer>` guesses.
- So a truncated answer marks an item the model could not solve and got stuck on. It is not a correct answer
  that ran out of room.

## 5. Caveats

- **Thin data.** 100 answers per model, prompt and side, 1 sample, so the intervals are wide. The 4k follow-up
  has 23-29 truncated answers per model and side.
- **The pooled r mixes models, sides and kinds of follow-up.** On the native side the measured solve rates are:
  - home: 0 of 23 (RL), 0 of 28 (parent), 0 of 5 (base);
  - away: 0 of 4 (RL), 2 of 22 (parent), 1 of 5 (base).

  Applying them per side rescues only away answers of the comparison models. That lowers their home advantage,
  so it makes the native DiDs slightly *less* negative: -14 vs the parent and -23 vs the base, against -16 and
  -24 under (a). This is exactly treatment (d). The conclusions stand: vs base robust, vs parent fragile.
- **Continuations exist only for some files.** The TinyZero native files are continuations (199, 200 and 200 of
  200 answers start with the pilot text). In the other files only 7 to 104 of 200 do: the runs share their
  first characters and then diverge, most likely from batch-dependent numerics in seeded sampling. So 0 of 51
  measures "this truncated answer would not have recovered", not the solve rate of a fresh sample on those
  items. Treatment (d) and the pooled 6% mix the two kinds.
- **Logistic fits are small-sample** (about 5 events per parameter): see section 4.
- **(c) selects on the outcome**, as above.

## 6. Proposals for analyze.py (implemented in EVAL-10)

Each output now carries them: `truncation.csv` (proposal 1), the columns added at the end of `did.csv`
(proposal 2), and the Truncation section of `exp1_summary.md` (all three). The checks use the main analysis's
item draws.

After the EVAL-10 review, proposal 2 is split in two, because a difference in truncation is not a fragile
conclusion:
- `differential_truncation` describes the data: the two models' truncation gaps differ. This flags the vs-base
  DiD, which is the robust one.
- `truncation_robust` describes the conclusion. A positive or negative DiD is robust ("yes") when its
  completed-only verdict is the same, and its significance survives past the measured rescue rate (Countdown:
  10 of 167, 0.060). Otherwise it is "no". An inconclusive DiD is "n/a".
- Pilot native vs base is "yes": completed-only negative, lost only at r = 0.571.
- The fragile vs-parent DiD is "n/a", because it is already inconclusive with the main draws (section 2).

1. Report truncation by side in `exp1_summary.md` and in a table: the rate per model, prompt and side, and the
   home minus away truncation gap with its interval. It is currently only in `parse_status.csv`, pooled over
   sides.
2. Flag a DiD as truncation-sensitive when the exposed and comparison models' truncation gaps differ, that is
   when the interval of their difference excludes 0. Report next to it the completed-only DiD and r* (or the r
   at which significance is lost).
3. Keep "truncated = wrong" as the primary rule. The -4k follow-up supports it: 0 of 51 exact continuations
   solved on the side where the gap is (0 of 70 continuations overall), and 10 of 97 fresh samples. State the rule and this evidence
   in the paper.
