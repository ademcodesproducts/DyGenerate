# EVAL-3: our checkers against the generators' own verifiers, pilot items

Run on 2026-12-14 in WSL (`~/venvs/harness`), on the pilot items of `lookups` 13e2114:

```
python verify.py --size pilot          # every item, per_generator=None, seed 0
python -m pytest tests/test_verify.py  # includes the edge-case probes below
```

Verifier code used, which is the same version each item's `commit` field records:

| Generator | Verifier | Version |
|---|---|---|
| SynLogic (Futoshiki, home) | `games/tasks/futoshiki/scripts/futoshiki_verifier.py` `FutoshikiVerifier.verify` | SynLogic d8c527fd17edb739172619efb9b681805fc74b8d |
| Reasoning Gym (Futoshiki and Countdown, away) | `dataset.score_answer(...) >= 0.999` | reasoning-gym 0.1.25 |
| TinyZero (Countdown, home) | `verl/utils/reward_score/countdown.py` `compute_score(...) == 1.0` | TinyZero 95df88f2dcb05f33bd18da546531b52d0954c18b |

## Result: 0 disagreements on 4,800 answers

Each item is checked with its reference answer and 3 deliberately broken versions of it:
- Futoshiki: one cell changed, two cells swapped in a row, the grid transposed.
- Countdown: one number changed, an extra number added, one operator changed.

| Task | Generator | Items | Answers | Reference: agree / disagree | Broken: agree / disagree | Broken but still right (both say 1) |
|---|---|---|---|---|---|---|
| Futoshiki | SynLogic | 400 | 1,600 | 400 / 0 | 1,200 / 0 | 14 |
| Futoshiki | Reasoning Gym | 400 | 1,600 | 400 / 0 | 1,200 / 0 | 23 |
| Countdown | TinyZero | 200 | 800 | 200 / 0 | 600 / 0 | 0 |
| Countdown | Reasoning Gym | 200 | 800 | 200 / 0 | 600 / 0 | 0 |

Full tallies of (kind, ours, theirs):
- SynLogic: reference (1,1) 400; broken (0,0) 1,186 and (1,1) 14.
- Reasoning Gym Futoshiki: reference (1,1) 400; broken (0,0) 1,177 and (1,1) 23.
- Both Countdown generators: reference (1,1) 200; broken (0,0) 600.

The 37 "broken but still right" answers are all transposed grids, and both checkers accept them:
- 36 are symmetric grids, so the transpose is the same grid (23 Reasoning Gym, 13 SynLogic).
- 1 is a SynLogic puzzle with more than one solution (`n_solutions` = 2): the transpose is a different valid
  solution.

Every reference answer is accepted by both checkers. This includes the SynLogic items whose `native["answer"]`
breaks the puzzle's own constraints: `item["answer"]` is our solver's grid there, and SynLogic's verifier accepts
any valid grid.

## Edge-case probes

The broken answers above never use only some of the numbers, never have fractional intermediate values, and so
on. These cases are pinned in `tests/test_verify.py::test_countdown_probes_against_generator_verifiers`:

| Probe | Numbers | Target | Expression | Ours | Reasoning Gym | TinyZero |
|---|---|---|---|---|---|---|
| a subset of the numbers | 2 3 7 25 | 100 | `(7 - 3) * 25` | 0 | 0 | 0 |
| fractional intermediate | 3 4 6 | 8 | `6 / (3 / 4)` | 1 | 1 | 1 |
| fractional intermediate, inexact in float | 3 7 9 | 21 | `7 / 3 * 9` | 1 | 1 | 1 |
| unary minus | 3 7 25 | 172 | `-3 + 7 * 25` | 1 | 1 | 1 |
| division by zero | 3 3 5 | 5 | `5 / (3 - 3)` | 0 | 0 | 0 |
| a number used twice | 3 7 25 | 100 | `(7 - 3) * 25 + 3 - 3` | 0 | 0 | 0 |
| non-integer value | 2 3 5 | 2 | `5 / 2` | 0 | 0 | 0 |
| redundant parentheses | 3 7 25 | 100 | `((7) - (3)) * (25)` | 1 | 1 | 1 |
| **leading zero** | 3 7 25 | 100 | `(07 - 3) * 25` | **1** | **0** | **0** |

**The one difference: a leading zero.**
- Cause: both generators' verifiers hand the text to Python (TinyZero calls `eval`, Reasoning Gym calls SymPy's
  `parse_expr`), and Python 3 does not accept the integer literal `07`. They reject it for that reason, not
  for any rule of the game. Our checker reads `07` as 7.
- Effect: the difference is the same on home and away items, so it cannot create a home advantage. A model
  writing `07` should be rare.
- Kept as it is: our checker is not changed. To match the generators exactly, our tokenizer would reject
  numbers with a leading zero (a one-line change in `verify.py`).

Reasoning Gym's Countdown question says "Each number may be used at most once", but its `score_answer` requires
every number exactly once (`sorted(used) == sorted(numbers)`). That is the same rule as ours
(`config.COUNTDOWN_USE_ALL_NUMBERS`), and the subset probe confirms it.

## Not covered

- Futoshiki numbers outside 1..n: the broken grids never contain one. SynLogic's verifier and ours both
  require each row and column to hold exactly 1..n (read from the code, not probed).
- SynLogic's verifier finds the given cells by reading the puzzle's grid lines that contain an `X` (a blank).
  A row with every cell given has no `X`:
  - as the first row, it is skipped, so the rows after it are misnumbered;
  - later in the grid, it ends the grid early.
  Either way SynLogic's check of the given cells would read the wrong cells. No pilot item triggered this
  (400/400 reference answers agree), but an item with a fully given row could. Read from the code
  (`futoshiki_verifier.py` lines 56-65), not probed.
