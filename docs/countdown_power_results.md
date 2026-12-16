# Countdown power run: the public-model home advantage with 20x more puzzles

Question: the pilot's Countdown difference-in-differences (DiD) intervals were 24-32 points wide, so a 5-15 point home advantage could have hidden inside them. This run narrows them.

Design: 1,000 puzzles per cell (sizes 3-6, both generators; the first 50 per cell are the pilot puzzles), canonical prompt only, 1 sample, 1,024 new tokens, three models
(`countdown-rl-3b` exposed, `qwen2.5-3b-instruct` parent, `qwen2.5-3b` base), Modal L40S, bf16. Item files `items/countdown_*_eval_power.jsonl` (`config.ITEM_COUNTS["power"]`).
Scored with the existing scripts into `harness-shared/results/power_cd/` (`run_power_scoring.sh`). Home generator: TinyZero-style. Away: Reasoning Gym. In range: 3 and 4 numbers.

## Result (in range, canonical prompt, 95% intervals, paired bootstrap over items)

| Model | Home advantage (home minus away) |
|---|---|
| Exposed (RL-trained) | **-17.4 [-20.1, -14.8]** |
| Parent (Qwen2.5-3B-Instruct) | -3.5 [-5.8, -1.3] |
| Base (Qwen2.5-3B) | -0.8 [-1.7, +0.1] |

| DiD (exposed minus comparison) | Estimate [95% interval] | Verdict |
|---|---|---|
| vs parent | **-13.9 [-17.2, -10.6]** | negative |
| vs base | **-16.6 [-19.4, -13.9]** | negative |

Accuracy by cell (exposed / parent): TinyZero 3 numbers 59.5 / 24.6, Reasoning Gym 3 numbers 72.5 / 26.1, TinyZero 4 numbers 13.9 / 4.6, Reasoning Gym 4 numbers 35.8 / 10.1.
Gain (exposed minus parent), accuracy / logit: TinyZero 3: +34.9 pp / +1.50; Reasoning Gym 3: +46.4 pp / +2.01; TinyZero 4: +9.3 pp / +1.21; Reasoning Gym 4: +25.7 pp / +1.60.
Truncation flag: differential truncation yes (exposed truncates more than the base by +5.8 pp [+3.5, +7.9] and than the parent by +5.1 pp [+1.7, +8.4]); the verdicts survive counting only completed answers (-17.3 and -13.0), so they are robust to it.

## What it shows

- With intervals about +-3 points instead of +-15, the DiD is significantly negative: the exposed model's gain from RL training is larger on the independent (away) generator than on its training-style (home) generator, in both
  accuracy and logit terms (logit gain home minus away: -0.51 at 3 numbers, -0.39 at 4 numbers; a quick calculation by the lead from the per-cell accuracies above, not a fitted model).
- So the public-model data do not show a home advantage and rule out a positive one of the sizes the pilot could not exclude (5-15 points) for this exposed model, task and prompt. This is the opposite sign to H1.
- Consistent with the controlled-exposure pilot: training on either generator improves both, with no generator-specific effect.

## Limits

- One exposed model (a reconstruction of the generator TinyZero-style, not the original script), one task, one prompt, one sample per puzzle. TinyZero's 4-number puzzles have fewer distinct solutions (median 5 vs 25), so the generators are not difficulty-matched; the
  logit check reduces but does not remove this confound (that needs the calibrated-difficulty matching the plan describes). Canonical prompt only: native prompts add generator-wording effects (see `docs/exp1_results.md`).
- Truncation is higher for the exposed model on TinyZero puzzles (loops); the completed-only reading agrees in sign and size.
