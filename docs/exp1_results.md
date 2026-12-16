# Exp 1 results: pilot, diagnostics and R2 (EVAL-11, 2026-12-16)

**How this file was made.**
- All numbers come from `score.py` and `analyze.py` (with the EVAL-10 truncation columns), run on the response
  files. No new analysis code was written.
- Datasets, each its own folder in `results/`:

  | Folder | Responses | Rows |
  |---|---|---|
  | `exp1/` | pilot, native and canonical prompts, 7 models | 8,600 |
  | `diag_4k/` | the three Countdown 3B models at 4,096 tokens | 2,400 |
  | `diag_training/` | `diag_4k` plus countdown-rl-3b-4k with its own training prompt | 2,800 |
  | `r2/` | three Futoshiki models at 16,384 tokens, SynLogic's prompt, 4x4 items only | 600 |

- `exp1/` covers the pilot response files only (`*_eval_pilot_{native,canonical}.jsonl`); smoke files are left
  out. llama3.2-3b-instruct is in `config.py` but has no responses.
- The six models also in `results/scores_pilot.csv` score identically: 0 differences in `correct` or
  `parse_status` over 7,200 rows.
- Design: 50 items per cell, 1 sample per item. Sampling: temperature 0.6, top_p 0.95, seed 1234.
- "In range" = the training range B: Countdown 3 and 4 numbers; Futoshiki 4x4, levels 0 and 1. So 100 items
  per side and model.
- **Home advantage (HA)** = home minus away accuracy, equal-weight over the in-range cells.
- **DiD** = the exposed model's HA minus the comparison model's.
- Intervals are 95%, from the paired item bootstrap (2,000 reps, seed 0). The verdict rules are in
  `docs/CONTRACTS.md` section 4.
- **The truncation flags** come from EVAL-10 (`did.csv`, `docs/truncation_analysis.md`):
  - "differential truncation": the two models' home minus away truncation gaps differ.
  - "robust": a positive or negative DiD keeps its verdict over completed answers only, and its significance
    survives past the measured rescue rate. That rate is Countdown only (0.060), from the pilot's 4k rerun.
  - "n/a": the DiD is not significant.

**Coverage of r1-distill-qwen-7b (16,384 tokens).**
- The canonical-prompt Reasoning Gym file has 200 of its 400 rows. The beyond-range 6x6 and 7x7 cells are
  missing and will not come. Every other cell, and every in-range cell, is complete.
- So its in-range HA and DiDs use complete data.
- Its canonical away (G4) and gold accuracies are averages over the cells it has. They are not comparable with
  the other models', and its canonical ranking-flip rows are not usable. None of its pairs swapped.

**Columns in the tables below.**
- Accuracy and HA are in points. "Home / away" columns are counts out of 100 in-range answers.
- Answers that are neither ok nor truncated are no answer, malformed, or boxed only (`\boxed{}` without
  `<answer>`; it counts only in the lenient score).
- DiDs are the exposed model minus the model on that row.

## Countdown (home generator TinyZero, away Reasoning Gym)

### Pilot, native prompt (1,024 tokens)

| Model (role) | Home acc | Away acc | HA [95%] | DiD [95%], verdict | Truncation flags | Truncated home / away | No answer h / a | Malformed h / a | Boxed only h / a |
|---|---|---|---|---|---|---|---|---|---|
| countdown-rl-3b (exposed) | 41 | 66 | -25 [-37, -13] | | | 23 / 4 | 0 / 0 | 0 / 3 | 8 / 7 |
| qwen2.5-3b-instruct (parent) | 14 | 23 | -9 [-19, +1] | -16 [-32, 0], inconclusive | differential no; robust n/a | 28 / 22 | 0 / 1 | 0 / 2 | 0 / 1 |
| qwen2.5-3b (base) | 2 | 3 | -1 [-5, +3] | **-24 [-37, -11], negative** | differential **yes** (gap difference +19 [+9, +30]); robust **yes** (completed only -16.9, negative; lost at r = 0.571) | 5 / 5 | 27 / 29 | 1 / 0 | 2 / 1 |

The vs-parent interval's upper end is 0 (-3e-18 before rounding): a boundary case, verdict inconclusive.

### Pilot, canonical prompt (1,024 tokens)

| Model (role) | Home acc | Away acc | HA [95%] | DiD [95%], verdict | Truncation flags | Truncated home / away | No answer h / a | Malformed h / a | Boxed only h / a |
|---|---|---|---|---|---|---|---|---|---|
| countdown-rl-3b (exposed) | 45 | 49 | -4 [-16, +8] | | | 14 / 9 | 1 / 0 | 2 / 5 | 2 / 4 |
| qwen2.5-3b-instruct (parent) | 15 | 19 | -4 [-14, +6] | 0 [-15, +15], inconclusive | differential no; n/a | 24 / 29 | 1 / 2 | 2 / 2 | 0 / 0 |
| qwen2.5-3b (base) | 1 | 0 | +1 [0, +3] | -5 [-17, +7], inconclusive | differential no; n/a | 1 / 3 | 10 / 12 | 0 / 1 | 0 / 0 |

### Diagnostic, native prompt, 4,096 tokens (`diag_4k`)

| Model (role) | Home acc | Away acc | HA [95%] | DiD [95%], verdict | Truncation flags | Truncated home / away | No answer h / a | Malformed h / a | Boxed only h / a |
|---|---|---|---|---|---|---|---|---|---|
| countdown-rl-3b-4k (exposed) | 41 | 61 | -20 [-31, -8] | | | 19 / 6 | 0 / 1 | 0 / 3 | 8 / 3 |
| qwen2.5-3b-instruct-4k (parent) | 14 | 27 | -13 [-24, -3] | -7 [-22, +9], inconclusive | differential no; n/a | 25 / 17 | 0 / 0 | 0 / 4 | 0 / 2 |
| qwen2.5-3b-4k (base) | 2 | 4 | -2 [-7, +2] | **-18 [-30, -5], negative** | differential **yes** (+13 [+3, +23]); robust **yes** (completed only -13.8, negative; lost at r = 0.414) | 5 / 5 | 27 / 27 | 1 / 0 | 2 / 1 |

### Diagnostic, canonical prompt, 4,096 tokens (`diag_4k`)

| Model (role) | Home acc | Away acc | HA [95%] | DiD [95%], verdict | Truncation flags | Truncated home / away | No answer h / a | Malformed h / a | Boxed only h / a |
|---|---|---|---|---|---|---|---|---|---|
| countdown-rl-3b-4k (exposed) | 44 | 47 | -3 [-15, +9] | | | 13 / 7 | 1 / 0 | 3 / 0 | 4 / 7 |
| qwen2.5-3b-instruct-4k (parent) | 15 | 21 | -6 [-17, +4] | +3 [-12, +18], inconclusive | differential no; n/a | 25 / 26 | 1 / 2 | 3 / 2 | 1 / 0 |
| qwen2.5-3b-4k (base) | 1 | 0 | +1 [0, +3] | -4 [-16, +8], inconclusive | differential no; n/a | 0 / 3 | 10 / 12 | 0 / 1 | 0 / 0 |

### Diagnostic, the exposed model's own training prompt, 4,096 tokens (`diag_training`)

Only countdown-rl-3b-4k got this prompt, so there is no DiD.

| Model (role) | Home acc | Away acc | HA [95%] | Truncated home / away | No answer, malformed, boxed only |
|---|---|---|---|---|---|
| countdown-rl-3b-4k (exposed) | 52 | 73 | -21 [-32, -9] | 4 / 1 | 0 on both sides |

The training prompt raises accuracy on both sides, but HA stays where it is under the native prompt (-20).
For reference only, since the comparison models did not get this prompt: the training-prompt HA minus the
parent's native HA is -8 [-22, +7], and minus the base model's native HA is -19 [-31, -7].

## Futoshiki (home generator SynLogic, away Reasoning Gym)

### Pilot, native prompt (8,192 tokens; R1-Distill 16,384)

| Model (role) | Home acc | Away acc | HA [95%] | DiD [95%], verdict | Truncation flags | Truncated home / away | No answer h / a | Malformed h / a | Boxed only h / a |
|---|---|---|---|---|---|---|---|---|---|
| synlogic-7b (exposed) | 9 | 3 | +6 [0, +13] | | | 2 / 0 | 0 / 0 | 3 / 4 | 0 / 0 |
| qwen2.5-7b (parent) | 4 | 1 | +3 [-1, +8] | +3 [-5, +11], inconclusive | differential no; n/a | 8 / 6 | 2 / 5 | 10 / 10 | 1 / 0 |
| qwen2.5-7b-instruct (broad) | 5 | 0 | +5 [+1, +10] | +1 [-6, +8], inconclusive | differential no; n/a | 0 / 1 | 0 / 0 | 1 / 5 | 0 / 0 |
| r1-distill-qwen-7b (broad) | 53 | 5 | +48 [+37, +59] | -42 [-53, -30], negative (see below) | differential no; robust yes (completed only -48.7, negative; kept up to r = 1) | 13 / 22 | 16 / **44** | 0 / 5 | 9 / 1 |

**R1-Distill's native HA of +48 goes with answer format, not with the puzzles.**
- With the canonical prompt, where both sides have the same answer format, its HA is 0 [-13, +13].
- With the native prompt, 44 of its 100 in-range Reasoning Gym answers score as no answer, against 16 on the
  SynLogic side. 38 of those 44 end, after `</think>`, with a grid (often a JSON `"answer"` block) but no
  `<answer>` tag. Under the contract they score as no answer. Whether those grids are right was not checked.
- So the native DiD of SynLogic-7B vs R1-Distill (-42, "negative") reflects R1-Distill's format failures on
  one side. It is not evidence about exposure.
- The truncation flag says only that the verdict does not depend on truncated answers.

### Pilot, canonical prompt (8,192 tokens; R1-Distill 16,384)

| Model (role) | Home acc | Away acc | HA [95%] | DiD [95%], verdict | Truncation flags | Truncated home / away | No answer h / a | Malformed h / a | Boxed only h / a |
|---|---|---|---|---|---|---|---|---|---|
| synlogic-7b (exposed) | 6 | 8 | -2 [-9, +5] | | | 2 / 6 | 0 / 0 | 0 / 1 | 0 / 0 |
| qwen2.5-7b (parent) | 4 | 2 | +2 [-2, +7] | -4 [-12, +4], inconclusive | differential no; n/a | 6 / 7 | 7 / 4 | 4 / 5 | 0 / 1 |
| qwen2.5-7b-instruct (broad) | 5 | 2 | +3 [-2, +8] | -5 [-14, +4], inconclusive | differential no; n/a | 0 / 3 | 0 / 0 | 0 / 2 | 0 / 0 |
| r1-distill-qwen-7b (broad) | 57 | 57 | 0 [-13, +13] | -2 [-16, +12], inconclusive | differential no; n/a | 20 / 13 | 10 / 14 | 0 / 0 | 1 / 0 |

**R1-Distill's truncation.**
- Overall, 815 of its 1,400 scored answers are truncated at 16,384 tokens (58%).
- Beyond range it is 74-76%, and accuracy there is 0.2-0.8%. In range it is 16.5-17.5% (35 of 200 native, 33
  of 200 canonical).
- The lead's figure of about 61% is over a different set of rows.

### R2: SynLogic's own prompt, 16,384 tokens, 4x4 in range only (`r2/`)

| Model (role) | Home acc | Away acc | HA [95%] | DiD [95%], verdict | Truncation flags | Truncated home / away | No answer h / a | Malformed h / a |
|---|---|---|---|---|---|---|---|---|
| synlogic-7b-16k (exposed) | 11 | 4 | +7 [0, +14] | | | 10 / 21 | 0 / 0 | 0 / 0 |
| qwen2.5-7b-16k (parent) | 1 | 1 | 0 [-3, +3] | +7 [-1, +15], inconclusive | differential **yes** (gap difference -14 [-26, -3]: SynLogic-7B truncates more on the away side); n/a | 8 / 5 | 3 / 4 | 10 / 4 |
| qwen2.5-7b-instruct-16k (broad) | 4 | 0 | +4 [+1, +8] | +3 [-4, +11], inconclusive | differential no; n/a | 1 / 1 | 0 / 0 | 1 / 2 |

**What changes with SynLogic's prompt.**
- 200 of SynLogic-7B's 200 answers contain `<think>`. Its median length is 1,198 tokens, against 39 tokens in
  range in the pilot.
- The comparison models also write `<think>` under this prompt: 200/200 (instruct) and 196/200 (base). So the
  tags follow the prompt, not one model.
- SynLogic-7B's accuracy stays low: 11% home and 4% away, against 6-9% and 3-8% in the pilot. That repeats the
  lead's summary in `results/diag_r2/r2_summary.txt` with the main analysis.
- The lead's pilot rows for qwen2.5-7b-instruct show n = 105, because they include the smoke answers. `exp1/`
  leaves them out.

## What the evidence supports

**H1 (home advantage: a model trained on a generator scores higher on it than on an independent one).**
- **Countdown: no home advantage for the exposed model under any prompt.**
  - Its in-range HA is negative with the native prompt (-25 pilot, -20 at 4k) and with its own training prompt
    (-21). It is near 0 with the canonical prompt (-4, -3).
  - The parent also does worse on TinyZero items: native -9 [-19, +1] (pilot) and -13 [-24, -3] (4k).
    TinyZero's in-range 4-number items have fewer solutions than Reasoning Gym's (`docs/truncation_analysis.md`
    section 4).
  - Against the base model, the native DiD is negative (-24, and -18 at 4k) and robust to truncation. But the
    base model is at the floor (0-4%), so this DiD is mostly the exposed model's own HA.
  - Against the parent, every DiD is inconclusive: native -16 [-32, 0] (a boundary case), -7 at 4k; canonical
    0 and +3.
- **Futoshiki: no evidence for or against.**
  - The exposed model, its parent and the broad Qwen model are at the floor: 0-9% in range, and 0-0.3% on the beyond-range home cells (G2).
  - SynLogic-7B's HA is +6 [0, +13] native and -2 [-9, +5] canonical. Every DiD against the parent and the
    broad Qwen model is inconclusive.
  - R2 rules out the prompt format as the cause of the low accuracy: 11% / 4% with SynLogic's own prompt, DiD
    +7 [-1, +15] vs parent, inconclusive.
  - R1-Distill is the only Futoshiki model off the floor in range: 57% on both sides, canonical HA 0. Its one
    significant DiD (native, -42) is an answer-format effect (above).
- **The pilot is underpowered for DiDs of the planned size.** The 95% DiD intervals are 24-32 points wide for
  Countdown and 14-28 points for Futoshiki. EVAL-7's power analysis (`docs/design_final.md`) gives the
  per-cell sizes for the final design.

**H2 (misranking: the home in-range benchmark G1 ranks models differently from gold = beyond-range home plus
all away cells).** From `ranking_flips.csv`:
- Pilot: 1 of 18 pairs swaps. Futoshiki native, qwen2.5-7b vs qwen2.5-7b-instruct: G1 4% vs 5%, gold 0.3% vs
  0.0%. It swaps in 48% of bootstrap reps, so it is a tie at the floor, not a misranking.
- Countdown: 0 of 6 pairs, in the pilot and at 4k.
- R2: 1 of 3 pairs, again the two floor models (G1 1% vs 4%, gold 1% vs 0%; 56% of reps).
- R1-Distill's canonical pairs are not usable (partial gold, above). None of them swapped.
- So the pilot shows no misranking. With most Futoshiki models at the floor, it can hardly show one there.
