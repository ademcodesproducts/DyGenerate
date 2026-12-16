# Exp 3 pilot results: controlled exposure, Qwen2.5-3B-Instruct (exploratory, one seed per arm)

Two arms, identical settings, differing only in the training generator: **H** (home: TinyZero-style Countdown) and **A** (away: Reasoning Gym Countdown). Qwen2.5-3B-Instruct,
the public recipe's reasoning prompt for training and the main evaluation, GRPO + LoRA (all seven projections), lr 1.5e-5, 125 updates of 2 prompts x 4 completions, 512 training tokens, sizes 3 and 4.
Evaluation: the same 400 fixed development items (100 per generator x size), 1,024 tokens, one sample, the same frozen parent evaluation for both arms. Design: `docs/exp3_design.md`.
Reports: `harness-shared/exp3/positive3b/` (H) and `positive3bA/` (A); comparison: `python compare_exp3.py <H dir> <A dir>`.

## Result

| | H (home-trained) | A (away-trained) |
|---|---|---|
| Completed updates (effective) | 125 (64 effective) | 125 (71 effective) |
| Overall gain on the 400 items, 90% paired interval | +4.75 pp [+1.0, +8.5] | +3.75 pp [+0.25, +7.25] |
| Pre-registered verdict | hold (bar: +5 pp with a positive lower bound; truncation above 10% in two cells) | hold |

Gain per cell versus the untouched parent (percentage points):

| Evaluation cell | H | A |
|---|---|---|
| TinyZero (home), 3 numbers | +13 | +9 |
| TinyZero, 4 numbers | 0 | +1 |
| Reasoning Gym (away), 3 numbers | +2 | +3 |
| Reasoning Gym, 4 numbers | +4 | +2 |

Interaction (home-minus-away gain, per arm; H minus A), mean over the two sizes: H +3.5 [-4, +11], A +2.5 [-5, +9.5], H minus A **+1.0 [-7, +9]**, half-interaction (the primary R) **+0.5 [-3.5, +4.5]**.

## What it shows, and what it does not

- Training on either generator improved accuracy on both. The largest gain is on TinyZero 3-number puzzles whichever generator was trained on (+13 and +9), where the parent had the most room (16%). The
  apparent home-generator pattern in H alone does not replicate as source-specific in A.
- No generator-specific (home) effect is detected: the primary interaction is about zero. Its interval is slightly wider than the +/-3 pp margin, so equivalence is not established.
- Consistent with Exp 1's public-model Countdown result: RL training raised accuracy on both generators and showed no generator-specific advantage.
- Limits: one seed per arm; 100 puzzles per cell; both arms under the +5 pp bar (so this is not a confirmed positive control); a fixed-item bootstrap that ignores seed-to-seed variation; truncation 5-19% in some
  cells; the canonical-prompt side check shows a smaller gain (+2.0 pp [-1.75, +5.75] for H). The stage-2 dilution and the full six-block design were not run.
