# Contracts between lanes

What the gen lane hands to the eval lane, and in what shape. The code is the reference. This file says which
parts other code depends on, so they do not change silently. Only the lead changes this file; ask with a
`CONTRACT` message.

## 1. Item files (gen → eval, committed)

- Path: `items/<task>_<generator>_<purpose>_<size>.jsonl`, plus `<same stem>.summary.json`.
  - task: `futoshiki`, `countdown`. generator: see `config.TASKS[task]["generators"]`.
  - purpose: `eval`, `train`, `calib`. size: `smoke`, `pilot`, `final`, `power` (1,000 per cell, 1 sample: the first 50 per cell are the
    pilot puzzles). The calibration pool (purpose `calib`, 1 sample) uses the sizes `calib_screen`, `calib_fit`, `calib_validation`
    (approved 2026-12-16; defined in `docs/calibration_pool.md`): they never mix with the eval presets.
- One JSON object per line, built by `items.make_item`:
  `id, task, generator, commit, params {size, level, native}, seed, purpose, region, puzzle, answer,
  answer_source, n_solutions, native_text, native, prompt_native, prompt_canonical, wrapper_version`.
- `id` is `items.item_id(task, generator, puzzle)`: stable across runs and machines.
- `puzzle` is the canonical form documented at the top of `items.py`. Every checker reads only this.
- `region` is `in_range` or `beyond_range` (training range B in `config.TASKS`).

## 2. Response files (gen → eval, in `HARNESS_SHARED/responses/`, not in git)

- Path: `responses/<model>/<item file stem>_<prompt version>.jsonl`, where `<model>` is a key of
  `config.MODELS` and the prompt version is `native`, `canonical`, `training` or `synlogic`.
- `training` (GEN-7, a diagnostic; docs/training_prompt.md) exists only for models with `"training_prompt": True`
  (`countdown-rl-3b-4k`): the exposed Countdown model's own training prompt (system message, user message, and the
  assistant prefill `"Let me solve this step by step.\n<think>"`), built at run time from `item["puzzle"]`. Its
  records hold only the generated text, so `text` starts inside `<think>` with no opening tag. They also carry
  `"prefill"` (the prefill string) and `wrapper_version: "t1"`, and the run's `run_log.jsonl` record carries
  `prefill` and `prompt_source`. Records of `native` and `canonical` have no `prefill` field. Score `training`
  responses separately; they are not part of the primary design.
- `synlogic` (GEN-8 R2; docs/repro_synlogic.md) is SynLogic's own prompt format for every Futoshiki model (refused for
  Countdown): SynLogic's training header, a blank line, then the puzzle rendered from `item["puzzle"]` with SynLogic's
  Futoshiki template (`X` for blanks, 1-based `(r,c) < (r,c)` constraints, `(none)` when a puzzle has none). It asks
  for `<think>...</think>` and `<answer>[[a b c d,...]]</answer>`. It is the same text for SynLogic and Reasoning Gym
  items, inside each model's usual format (chat template or plain frame). Records carry `wrapper_version: "s1"` and
  no `prefill`. It runs on the `-16k` model variants (16,384 new tokens), whose files are separate from the pilot's:
  score them separately.
- One JSON object per sample, written by `run_vllm.py`:
  `item_id, model, hf_id, revision, prompt_version, wrapper_version, item_file, sample, text, finish_reason,
  gen_tokens, max_new_tokens, stop, machine, dtype, vllm`.
- `stop` is the list of stop strings the sample was generated with: `["\nUser:"]` for base models (format
  `plain`), `[]` for chat models. vLLM leaves the stop string out of `text`, and `finish_reason` is `"stop"`
  for a stop string as for the end token. `score.py` does not read `stop`; its plain-frame cut still applies.
- `machine` is the `config.MACHINES` profile that wrote the record (`kaggle_t4x2`, `rtx4060`, `modal_l40s`) and
  `dtype` the weights' precision (`half` or `bfloat16`). All of a model's item files, home and away, run on one
  machine, so precision never differs between home and away; these fields let `score.py` users check that.
- `responses/<model>/run_log.jsonl` holds one record per run: time, throughput, truncation count, machine, dtype,
  stop strings, and `vllm_env`: the run's `VLLM_*` environment settings (names that look like secrets are left
  out), e.g. `{"VLLM_USE_FLASHINFER_SAMPLER": "0"}` on Modal.
- A run on Modal or Kaggle must write exactly this layout, so `score.py` needs no change.
- Files are append-only and resumable: rerunning skips items that already have all their samples.

## 3. Scores (eval, in `HARNESS_SHARED/results/`)

- `results/scores.csv`, one row per sample, written by `score.py`:
  `model, role, task, generator, home_away, region, size, level, prompt_version, wrapper_version, item_file,
  item_id, sample, correct, correct_lenient, parse_status, gen_tokens, n_solutions`.
- `parse_status` is one of `ok`, `truncated`, `no_answer`, `malformed`, `boxed_only`.
- Scoring rules (decided 2026-12-14, EVAL-2):
  - When a response contains `</think>`, only `<answer>` blocks after the last `</think>` count. Without
    `</think>`, the last `<answer>` block anywhere counts, as before.
    So a response cut off by the token limit before `</think>` is read whole, and a draft answer inside its
    reasoning can count. How often this happens is checked on the first real responses.
  - A plain-frame response (base models) is cut at the first `\nUser:` before parsing. The answer turn then
    counts as finished, not truncated, even if generation hit the token limit afterwards.
  - A response cut off by the token limit stays `truncated` even if it contains `\boxed{...}`: it gets neither
    `boxed_only` nor lenient credit.
  - `\boxed{...}` is not an answer in the main score: such a response gets `boxed_only` and `correct = 0`.
  - `correct_lenient` equals `correct`, except that a `boxed_only` row is checked against its boxed answer.
    The main analysis uses `correct`. `correct_lenient` is a sensitivity check that analyze.py reports per
    model, so a model is never ranked low only for answering in the wrong format.
- Answer-selection rules added 2026-12-15 (EVAL-6, from the first pilot responses):
  - If a prose mention of the tag (for example "inside `<answer>` tags is:") opens the last matched block, only
    the text after the last `<answer>` inside that block is read.
  - Unclosed final answer: applies only when the text read (after the cuts above) has no closed
    `<answer>...</answer>` block at all, so it never overrides a closed answer. Then, if the response is
    finished and its final `<answer>` is never closed, the text from that tag (leading whitespace skipped) up
    to a ``` fence or a blank line is read. "Finished" means not `length`, or cut at the plain-frame `\nUser:`
    (which counts as finished even at the token limit, as above).
  - That text counts only if it is a complete answer; otherwise the rules above apply unchanged. "Complete"
    means the task's block parser accepts it: for Futoshiki, n rows of n numbers; for Countdown, only a
    character check (digits, `+ - * / ( )` and the "=" rule), so a cut-off sum such as `(7 - 3) *` is read
    and scores 0.

## 4. Analysis outputs (eval, in `HARNESS_SHARED/results/`)

- `exp1_summary.md`, `accuracy_by_cell.csv`, `parse_status.csv`, the per-analysis tables and plots written by
  `analyze.py`. Anything meant for the paper is copied into the repo deliberately, not written there.
- Sensitivity outputs (only when `scores.csv` has `correct_lenient`):
  - `sensitivity.csv`: per model, the boxed_only rate, and the home advantage and DiD with strict and lenient
    intervals;
  - `sensitivity_did.csv`: the full lenient DiD table.

  The strict and lenient analyses of a (task, prompt version) use the same bootstrap draws.
- `solution_counts.csv` (Futoshiki only; a secondary check, never a headline): home items split by
  `n_solutions` into unique (1) and multi (2+). One row per prompt version, analysis, model and cell, with
  `n_unique`, `n_multi`, `n_away`, `eligible`, `estimate`, `ci_low`, `ci_high` and, for DiD rows, `versus` and
  `verdict`.
  - Analyses: `acc_unique` and `acc_multi` for every home cell; `ease` (multi minus unique), `ha_unique`,
    `ha_multi`, `did_unique` and `did_multi` for each eligible cell and pooled over them.
  - A cell is eligible when both home groups have at least `analyze.MIN_ITEMS_PER_GROUP` (10) items.
  - It uses the same paired bootstrap method and seed as the main analysis: paired across models, resampled within
    each (group, size, level). Only the away-cell draws coincide with the main analysis's; the home groups are
    resampled separately.
  - Pooled values are an equal-weight mean over eligible cells, which may mix in-range and beyond-range cells, so
    they are not directly comparable with the main DiD (pooled over the in-range cells).
- Verdict values, in every table that has them (`did.csv`, `sensitivity.csv`, `sensitivity_did.csv`,
  `solution_counts.csv`): `positive`, `negative`, `equivalent to zero (within +/-N pts)`, `inconclusive`, and
  `n/a` when the estimate or its interval is missing (no data for a model in that group or cell).
  Interval bounds are rounded to 9 decimals before the verdict, so float noise at 0 (such as -3e-18) never
  counts as below or above 0.
- `verify.py --size <size>` writes `results/crosscheck_disagreements.json` (a list; empty when our checkers agree
  with the generators').

## 5. Reproduction runs (gen, outside the main analysis)

- GEN-8 R1 reproduces SynLogic's reported SynLogic-Val score (docs/repro_synlogic.md). Its data file
  `repro/synlogic_easy_val.jsonl` (committed; not an item file, never in `items/`) holds the 270 SynLogic-Easy
  validation rows: `id, task ("synlogic_val"), data_source (SynLogic task name), purpose ("repro"), prompt_native (the
  dataset's user message, verbatim), wrapper_version ("synlogic-val"), game_data (SynLogic's game_data_str), source`.
- It runs with prompt version `native` and `--responses-subdir repro_synlogic` (run_vllm.py, modal_app.py, the
  launcher's `responses_subdir` key). Response records have the section 2 format and go to
  `responses/repro_synlogic/<model>/synlogic_easy_val_native.jsonl`, with that folder's own `run_log.jsonl`.
  `score.py` reads `responses/*/*.jsonl` only, so it never sees them; the main analysis never includes them.
  The tools refuse `repro/` files without the sub-folder, and `items/` files with it.
- `repro_synlogic.py score` writes `results/repro_synlogic/`:
  - `scores.csv`, one row per sample: `model, item_id, data_source, sample, format_ok, correct_ungated,
    correct_gated, finish_reason, gen_tokens, error`;
  - `per_task.csv`;
  - `summary.md` (avg@k with a 95% bootstrap interval over items, the verdict against the paper's number).
  `correct_gated` applies SynLogic's training format rule (`docs/reward_example.py`); `correct_ungated` is the
  verifier alone on the same extracted answer.

## Changing a contract

1. Send `CONTRACT <task>` to the lead with the field, the reason and who reads it.
2. The lead updates this file, and the lane makes the code change in its branch.
3. Existing data files that break are regenerated, not patched by hand.
