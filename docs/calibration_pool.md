# CALIB-0 | Offline inputs and spending plan

**Decision for the lead.** At the assumed $2.60/hour with one launch per row,
the priority screen costs at most **$11.744** before external overhead. Reserve
another $10.747 for Countdown expansion only if the screen warrants it.
The combined unrounded ceiling is **$22.49**. Verify actual rate, available
balance and approval before any paid action. No resumption or retry is included.
Every row of [runs.toml](../runs.toml) is disabled.

| Selection | Rows | Answers | Cap including backstops, USD |
|---|---:|---:|---:|
| All `s1-cal-cd-*` | 8 | 640 | 6.587 |
| `s1-cal-fu-q7` and `s1-cal-fu-r7` | 2 | 320 | 5.157 |
| All `s2-cal-cd-*` after review | 8 | 18,560 | 10.747 |
| Both tasks, all screens only (alternative) | 16 | 1,920 | 22.794 |
| Both tasks, both stages (outside budget) | 32 | 38,400 | 133.207 |

Rows round up independently to mills. Sum unrounded costs before rounding.
If funding is lower, drop Futoshiki first. Countdown alone costs at most
$17.334 across both stages. The two Futoshiki screens check feasibility only.
Drop its other six screens and all Futoshiki expansion under the $25 limit.
Do not authorize all rows together. Each start or resume needs its own budget
check including any spend to date. Caps limit attempts and may interrupt work.

## Integration

Apply [calib_models.patch](calib_models.patch) to config.py after review.
It adds distinct cal-cd and cal-fu keys so responses stay separate from the pilot.
The lead also owns the following insertion in config.ITEM_COUNTS.

```diff
 ITEM_COUNTS = {
+    "calib_screen": {"per_cell": 10, "samples": 1},
+    "calib_fit": {"per_cell_by_task": {"countdown": 140, "futoshiki": 65}, "samples": 1},
+    "calib_validation": {"per_cell_by_task": {"countdown": 150, "futoshiki": 75}, "samples": 1},
```

The task-specific counts document the split. The ordinary make_items CLI
accepts scalar presets only and does not enforce these cross-generator exclusions.
Use [calibration_pool.py](../calibration_pool.py) for regeneration. The run
planner parses only the last filename segment for a default sample count.
All jobs explicitly set samples = 1, canonical only, no limit. The manifest
works independently of the three metadata entries. Keep the temperature,
top-p and per-ID seed rule in config.py and run_vllm.py. Preserve this
unapproved template and keep the lead's launch decisions in the shared copy.

## Banks and disjointness

In WSL, with HARNESS_SHARED pointing at the existing local external data,
`python -B calibration_pool.py` calls make_items.make_one and both existing
adapters. It refuses to replace differing files. Use `--check` to audit the
saved bank and sidecars. The SynLogic source revision is cached for generation
and rechecked before yielding files. Each sidecar records counts, source,
unique-solution share where applicable, and LF SHA256.

Each task has 1,200 fit and 1,200 validation puzzles. Per generator and cell,
screen contains the first 10 accepted fit items. Concatenate screen and fit
for the full fitting sample. Validation remains separate. Countdown sizes
3 through 6 use level 0. Futoshiki sizes 4 through 7 cross levels 0 and 1.
Each seed block is half-open, length 12,500. Start at 2,000,000 plus
100,000 times the zero-based size-major cell index plus 12,500 times the
block index. Block index is 4t + 2g + v. Task t is 0 for Countdown and 1 for
Futoshiki, g is 0 for home and 1 for Reasoning Gym, v is 1 for validation
and 0 otherwise. All blocks fit below 3,000,000. Exp 3 starts at 4,000,000.

Reject canonical duplicates across splits, generators, existing evaluation
files (including the 8,000 Countdown power items at 3450725), public training parquet rows and both Exp 3 banks. Check item IDs,
reference answers, distinct seeds and cell quotas. New evaluation draws must
exclude this bank too. Future additions require another overlap check.

## Calibration panel

These are the eight ungated entries in the earlier 12-card review. There was
no larger eligible subset to optimize for price. Hugging Face revision metadata
returned gated=false for each pin. Dates below are last commits of the pinned
safetensors shards. Architecture support is listed for Qwen2ForCausalLM,
MistralForCausalLM and Phi3ForCausalLM in the
[vLLM 0.34.0 registry](https://docs.vllm.ai/en/v0.34.0/models/supported_models/).
Single-user chat templates are present. Metadata checks cannot certify runtime,
clean pretraining or informative answers.

| Key suffix | Pinned repository | Weight date | Revision |
|---|---|---|---|
| q3 | [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1) | 2024-09-17 | `aa8e72537993ba99e69dfaafa59ed015b17504d1` |
| q7 | [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28) | 2024-09-16 | `a09a35458c702b33eeacc393d103063234e8bc28` |
| m7 | [mistralai/Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3/tree/c170c708c41dac9275d15a8fff4eca08d52bab71) | 2024-05-22 | `c170c708c41dac9275d15a8fff4eca08d52bab71` |
| phi | [microsoft/Phi-3.5-mini-instruct](https://huggingface.co/microsoft/Phi-3.5-mini-instruct/tree/2fe192450127e6a83f7441aef6e3ca586c338b77) | 2024-08-17 | `2fe192450127e6a83f7441aef6e3ca586c338b77` |
| r15 | [deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B/tree/ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562) | 2025-01-20 | `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562` |
| r7 | [deepseek-ai/DeepSeek-R1-Distill-Qwen-7B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/tree/916b56a44061fd5cd7d6a8fb632557ed4f724f60) | 2025-01-20 | `916b56a44061fd5cd7d6a8fb632557ed4f724f60` |
| q05 | [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) | 2024-09-16 | `7ae557604adf67be50417f59c2c2f167def9a775` |
| q15 | [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) | 2024-09-17 | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |

Weight dates precede the named [Countdown dataset](https://huggingface.co/api/datasets/Jiayi-Pan/Countdown-Tasks-3to4),
[Reasoning Gym package](https://pypi.org/project/reasoning-gym/0.1.5/) and
[SynLogic release](https://github.com/MiniMax-AI/SynLogic) used for provenance
screening. Earlier puzzle variants and teacher data remain possible. R1
distills are especially uncertain. Report sensitivity excluding both, and
do not treat Qwen variants as independent families. Small models may be at
floor. Excluding two leaves only six, below the minimum for Gate B.

## Throughput and caps

Input evidence is the L40S canonical pilot run_log.jsonl in each checkpoint
folder under shared responses. Qwen 3B Instruct took 17.2 + 17.1 s for 400
Countdown answers, consistent with [design_final.md](design_final.md).
Qwen 7B Instruct took 946.2 + 1,066.7 s for 800 Futoshiki answers. R1 7B
took 5,776.1 s for 400 SynLogic answers. Its missing away log cannot establish
an away rate. No new inference was used.

Each entry lists seconds per answer, estimated generation-only dollars for
2,400 answers, then stage 1 and 2 caps in hours. An asterisk denotes a direct
measurement for that checkpoint and task. All other rates are planning proxies.
Use Qwen 3B as the small Countdown reference, double for the larger models,
and quadruple for distills with unknown length. Use the Qwen 7B Futoshiki
rate for ordinary instruct models and the R1 7B rate for both distills.
These proxies deliberately give no discount for a smaller parameter count.
Batch size, truncation, answer length, model loading and queueing may change cost.

| Model | Countdown s / USD / hours | Futoshiki s / USD / hours |
|---|---|---|
| q05 | 0.086 / 0.15 / 0.15 + 0.30 | 2.516 / 4.36 / 0.40 + 2.50 |
| q15 | 0.086 / 0.15 / 0.15 + 0.30 | 2.516 / 4.36 / 0.40 + 2.50 |
| q3 | 0.086* / 0.15 / 0.15 + 0.30 | 2.516 / 4.36 / 0.40 + 2.50 |
| phi | 0.172 / 0.30 / 0.15 + 0.30 | 2.516 / 4.36 / 0.40 + 2.50 |
| q7 | 0.172 / 0.30 / 0.15 + 0.30 | 2.516* / 4.36 / 0.40 + 2.50 |
| m7 | 0.172 / 0.30 / 0.15 + 0.30 | 2.516 / 4.36 / 0.40 + 2.50 |
| r15 | 0.343 / 0.59 / 0.15 + 0.50 | 14.440 / 25.03 / 1.25 + 11 |
| r7 | 0.343 / 0.59 / 0.15 + 0.50 | 14.440* / 25.03 / 1.25 + 11 |

Countdown uses 1,024 output tokens and batch 64. Futoshiki uses 8,192,
or 16,384 for distills, and batch 200. Distill Countdown accuracy could be
length-limited. Each cap adds the planner's 10-minute backstop to the spending
calculation. Price and backstops are estimates of exposure, not invoices.

## Stage decisions

1. Check completed screen counts, mixed successes and failures per model and
   generator, mixed-item counts per cell, missing answers, truncation, parse
   failures and model-family diversity. An all-zero cell or single-source
   success needs review. Disclose exclusions before opening validation.
2. If there are too few informative anchors, stop expansion and propose
   replacements. If coverage and spend permit, stage 2 fills the remaining
   fit and independent validation files. Keep validation outcomes sealed
   until feature selection, respondent eligibility and fitting are frozen.
3. Fit the [explanatory model](irt_calibration.md) on fit only. Compare predicted
   difficulties with independently estimated free validation difficulties on
   the same respondents. Inspect extremes, split-half reliability and family
   sensitivity. The proposed Gate B correlation is 0.70 with at least eight
   vetted respondents. A floor or unreliable anchors leave the gate unjudged.
   Pilot-mode calibrate.py does not perform this independent validation.

## File digests

| Item file | Rows | SHA256 (LF) |
|---|---:|---|
| `countdown_reasoning_gym_calib_fit.jsonl` | 560 | `ddcf3afafc5c9e079354946d51d7846197166d747222af0792568fb652d479bc` |
| `countdown_reasoning_gym_calib_screen.jsonl` | 40 | `aef16eb76a921ce9344c871a698f83c20e99c95c820e0fd18ae3c61a00094ee8` |
| `countdown_reasoning_gym_calib_validation.jsonl` | 600 | `f9862f43535158f727ca86033b8a0e5a7f8fc1f776cfdf1a6e63fee30da0f87f` |
| `countdown_tinyzero_calib_fit.jsonl` | 560 | `03edabcd9659d834f8e2d7bf74c6fbe7dc96dd4149b0fa928b33abe08e87bdac` |
| `countdown_tinyzero_calib_screen.jsonl` | 40 | `1f2c4c7940097508c849f3f75f187456758b6f8821eed0844376877e0e027eca` |
| `countdown_tinyzero_calib_validation.jsonl` | 600 | `a0141702a9a13d077d34c329310fa65704ff70accd12a99a882083e481a92307` |
| `futoshiki_reasoning_gym_calib_fit.jsonl` | 520 | `a11af1e872423aa32b0e5a956a9bbd41671802371b8f339841ae289b51a1620b` |
| `futoshiki_reasoning_gym_calib_screen.jsonl` | 80 | `423fe0d813e6932f3bfa2085de0d35ceb123872d07a4aa9d77c9af4d6b45a8eb` |
| `futoshiki_reasoning_gym_calib_validation.jsonl` | 600 | `52fa654bb60f8169312c6f93aa57ada65eb52b3c87f901656c55074219f16be9` |
| `futoshiki_synlogic_calib_fit.jsonl` | 520 | `6ffcd14b3a50baafa36c2365c391f96ad9a22b61b36fdcff2126c63f465f02d7` |
| `futoshiki_synlogic_calib_screen.jsonl` | 80 | `56a917e85143e295379ffaa71c2e87e8d2787f0f239a07c552518e197d66d661` |
| `futoshiki_synlogic_calib_validation.jsonl` | 600 | `302e4d9580aff5e05abca92bcb05eac33a97e712ddbe48a9ec1eb42c1cd490e4` |
