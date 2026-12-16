# Reproducing SynLogic's reported performance (GEN-8, phase 1: research only)

Question: before reading anything into SynLogic-7B's 6-10% on our 4x4 Futoshiki items, does our harness
reproduce what SynLogic reports under SynLogic's own evaluation conditions? This document collects what SynLogic
reports, how, and every difference from our harness, and proposes a reproduction run. Nothing here was run on a
GPU. Read on 2026-12-15/16.

Sources:
- the paper, arXiv:2505.19641 (HTML v4, 4 Jun 2025): <https://arxiv.org/abs/2505.19641>;
- the model card <https://huggingface.co/MiniMaxAI/SynLogic-7B> and the dataset card
  <https://huggingface.co/datasets/MiniMaxAI/SynLogic>;
- the dataset's validation splits, downloaded as parquet (`easy/validation`, `hard/validation`, via the Hugging
  Face parquet API);
- the SynLogic repo at d8c527f (`external/SynLogic`): the Futoshiki generator, prompt and verifier,
  `docs/reward_example.py`;
- our own pilot responses and scores (read only).

## 1. What SynLogic reports

**No Futoshiki-specific number is reported anywhere.** The paper, the model card and the dataset card have no
per-task table. The paper's Figure 2 plots per-task avg@8 and pass@8 ("(a) 7B models on SynLogic-Easy"), but the
plotted models are not named and the values are visual only.

The only in-domain number is **SynLogic-Val overall**, paper Table 2 ("Evaluation accuracy (%) of 7B and 32B
models"; "For 7B models, SynLogic-Val refers to SynLogic-Easy"; "SynLogic-Val and AIME 2024 reported as avg@8"):

| Model | SynLogic-Val (Easy, avg@8) | KOR-Bench | BBH | BBEH |
|---|---|---|---|---|
| Qwen2.5-7B-Base | 2.8 | 11.6 | 45.2 | 3.8 |
| Qwen2.5-7B-Instruct | 9.0 | 38.6 | 62.7 | 12.4 |
| SynLogic-7B | 44.4 | 48.1 | 66.5 | 8.0 |

The model card repeats only the KOR-Bench/BBH/BBEH and math columns, not SynLogic-Val.

## 2. SynLogic's evaluation conditions

| Item | What is stated | Source |
|---|---|---|
| Evaluation set | SynLogic-Easy validation: 10 samples per task, 27 tasks, 270 rows (Futoshiki: 10 rows, all 4x4). The Hard split has 35 tasks, 350 rows. | paper §2.3; parquet |
| Base model | Qwen2.5-7B-Base (model card: "built on Qwen2.5-7B-Base"; model tree: Qwen/Qwen2.5-7B) | paper §3, card |
| Training data | SynLogic-Easy, ~16k rows (our copy: 15,837 rows, 27 tasks, 600 Futoshiki) | paper §2.3, card |
| Training | GRPO with DAPO techniques; group size 16, lr 1e-6, max prompt 2,048, **max response 16,384**, clip 0.2/0.28; steps not stated | paper App. B.1.2 |
| Prompt | One user message, no system message: the instruction header below, then the task's question | paper Fig. 3; parquet `prompt` field |
| Chat template | Not stated. The `prompt` field is a chat-format list (`[{"role": "user", ...}]`), as verl expects, so presumably rendered with the model's chat template. Base models: not stated. | inferred |
| Sampling | **Not stated**: temperature, top_p, max new tokens and evaluation framework are not given anywhere. "Zero-shot". avg@8. | paper §3.1.4, App. B |
| Response length | 7B responses reach ~2,500 tokens during training | paper §3.2.3, card |
| Verifier | The task's rule-based verifier (`task2verifier.py`); reward = format × correctness | paper §3.1.2; `docs/reward_example.py` |

The instruction header (paper Figure 3; identical in every validation prompt):

> Solve the following problem step by step. First, think about the reasoning process in the mind and then provide
> the answer. The reasoning process is enclosed within <think> </think> and the final answer is enclosed within
> <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here</answer>.

The Futoshiki question that follows (Easy) gives the rules, the grid with `X` for blanks, 1-based constraints
such as `(2,3) < (3,3)`, and asks for the answer "wrapped in double square brackets", e.g. `[[A B C,D E F,G H I]]`.

How a response is scored (`docs/reward_example.py`; the paper's Eq. 1 says the same):
- Format: the response must start with `<think>`, end with `</answer>`, and contain exactly one each of `<think>`,
  `</think>`, `<answer>` and `</answer>`. Otherwise the score is 0.
- Answer: the text after `</think>`, then the first `<answer>...</answer>`. For Futoshiki the verifier takes the
  last `[[...]]` in it.
- `FutoshikiVerifier` accepts **any** grid that is a Latin square, keeps the prefilled numbers and satisfies every
  inequality. The stored answer is not used. So a puzzle with several solutions accepts all of them, and a
  puzzle with none accepts nothing.
- Whether evaluation used the same format gate as training is not stated.

## 3. Unsolvable and multi-solution puzzles (affects how the results are described)

SynLogic's Futoshiki generator picks each inequality's direction at random, independently of the grid it drew
(`futoshiki_generator.py`, line 56: `sign = random.choice(['>', '<'])`). So a puzzle may have no solution, and the
stored "answer" (the grid drawn first) usually violates the puzzle's own inequalities. The paper says "All
generated instances undergo automated checks for correctness and solvability" (§2); for Futoshiki in the released
data that is not the case.

I checked every Futoshiki validation puzzle with **SynLogic's own `FutoshikiVerifier`**, trying every Latin
square of the right size (576 for 4x4, 161,280 for 5x5), and our solver agrees on each puzzle:

| Split | Puzzles | Accepting no grid (unsolvable) | Accepting exactly one | Accepting several | Stored answer accepted |
|---|---|---|---|---|---|
| Easy validation (4x4) | 10 | **6** | 0 | 4 (5, 8, 11, 24 grids) | **0 / 10** |
| Hard validation (4x4, 5x5) | 10 | 6 | 0 | 4 (12-16 grids) | 3 / 10 |

- Futoshiki accuracy on SynLogic-Easy validation **cannot exceed 40%** for any model. The remaining 4 puzzles
  each have 5-24 accepted grids.
- The 270-row overall number (44.4) includes these 10 rows. Other tasks were not checked for the same problem.
- The training data has the same problem. In SynLogic-Easy train, 241 of the 600 Futoshiki rows (40%) are
  unsolvable: 39 of 308 at (2 inequalities, 2 givens) and 202 of 292 at (4 inequalities, 3 givens), i.e. 69% of
  the harder setting. Only 100 of 600 stored answers pass the verifier. Of the solvable rows, 40 have a unique
  solution and 319 have several. SynLogic-7B's Futoshiki reward was therefore always 0 on 40% of its Futoshiki
  training puzzles, and almost all the rest have several valid answers.
- Our items differ here on purpose: `make_items.py` keeps only solvable puzzles. It rejected 3,259 unsolvable
  SynLogic draws for the pilot, 84 of them at 4x4. It uses our solver's answer as the reference (the stored one
  failed for 377 kept items), and it records `n_solutions`. Our checker, like SynLogic's, accepts any valid grid.

## 4. Why our 6-10% is not yet comparable: SynLogic-7B does not reason under our prompt

From our Futoshiki pilot (scores.csv, synlogic-7b, 4x4, 100 items per generator and prompt version):

- Accuracy on 4x4: 3-9%. The median response is **39-51 tokens** on 4x4 (57-71 on 5x5). The paper says ~2,500.
- Of the 400 SynLogic-native responses, **none** contain `<think>`. The quartiles are 57, 79 and 549 tokens. A
  typical response is the bare `<answer>` grid with no reasoning.
- The parents behave differently on the same prompt: Qwen2.5-7B-Instruct writes ~900 tokens per response.

Our wrapper ("Think it through step by step, then give your final grid inside <answer> </answer> tags as n lines
of n space-separated numbers ...") never shows SynLogic-7B the instruction header it was trained on. The model
then answers in one shot. **The 6-10% measures SynLogic-7B outside its trained mode.** It says nothing yet about
what Futoshiki training did, and the home-vs-away comparison is made in that mode too. Until a run with
SynLogic's own prompt exists, I would describe the Futoshiki result as "under a shared prompt that does not
trigger SynLogic-7B's reasoning format", not as SynLogic-7B's ability.

## 5. Every difference between SynLogic's evaluation and our harness

| | SynLogic evaluation | Our harness (Futoshiki pilot) |
|---|---|---|
| Items | SynLogic-Easy validation, 10 Futoshiki (all 4x4), 6 of them unsolvable | Our draws from SynLogic's generator and Reasoning Gym's, 4x4 to 7x7, solvable only, 50 per cell |
| Instruction | SynLogic header (think/answer tags), then the task's own question | Our shared wrapper; no header; no `<think>` instruction |
| Question text | SynLogic's full question incl. "Solving tips" and the `[[...]]` answer format | native: SynLogic's text with the answer-format lines removed; canonical: our re-rendering |
| Answer format | `<think>...</think><answer>[[a b c d,...]]</answer>` | `<answer>` with n lines of n numbers |
| Chat template | presumably the model's, one user message | the model's, one user message (base models: our plain frame) |
| Sampling | not stated; avg@8 | temperature 0.6, top_p 0.95, seed per request; 1 sample |
| Max new tokens | not stated (training: 16,384) | 8,192 (synlogic-7b) |
| Scoring | format gate × verifier; answer = first `<answer>` after `</think>`, last `[[...]]` in it | parse.py: last `<answer>` after the last `</think>`, grid lines; no format gate; our checker (same acceptance rule) |
| Unsolvable puzzles | included (score 0 for every model) | excluded |
| Hardware | not stated | Modal L40S, bf16, vLLM 0.34 |

## 6. Proposed reproduction (phase 2, needs approval; nothing is launched)

Two stages. R1 checks the harness against the only number SynLogic reports. R2 answers our actual question for
Futoshiki.

**R1: SynLogic-Easy validation, overall.**
- Items: the 270 rows of SynLogic-Easy validation, used as they are. The `prompt` field is the user message,
  rendered with the model's chat template. Kept outside `items/` and out of the main analysis; the file layout
  and contract wording are for the lead.
- Models: synlogic-7b (target 44.4) and qwen2.5-7b-instruct (target 9.0). qwen2.5-7b base (2.8) is optional:
  base models tend to run to the token limit, so it is the most expensive per point of information.
- Settings: 4 samples per item (avg@4 estimates the same quantity as avg@8, a little noisier), temperature 0.6,
  top_p 0.95 (not stated by SynLogic; ours), max new tokens 16,384 (SynLogic's training limit), max model length
  18,432, bf16 on the L40S.
- Scoring: SynLogic's own verifiers (`task2verifier.py`, deps numpy/nltk/sympy/math-verify), reported two ways:
  with `reward_example.py`'s format gate, and verifier only. Also per task, with Futoshiki against its 40%
  ceiling.
- Reproduced if synlogic-7b's avg@4 (verifier with format gate) is within ±6 points of 44.4 and its 95% interval
  (bootstrap over the 270 items) contains 44.4, and qwen2.5-7b-instruct stays below 15.
  - The ±6 allows for the unknown sampling settings and an item-level standard error of about 2.5-3 points.
  - If the gated and ungated numbers bracket 44.4, report both and call it reproduced within the format rule's
    range.
- Cost (Modal L40S, $2.2/h):
  - synlogic-7b: 1,080 responses × ~2,500 tokens = ~2.7M tokens. At 600-1,500 tok/s (our pilot measured
    ~600-720 tok/s at batch 200) that is 0.5-1.25 h, $1.1-2.8. Cap: `cap_hours = 2` (worst case $4.8 with the
    backstop).
  - qwen2.5-7b-instruct: ~1M tokens, cap 1 h ($2.6 worst case).
  - Together: expected $2-4, cap about $7.5.

**R2: our Futoshiki items under SynLogic's own prompt (the comparison that matters).**
- A third Futoshiki prompt version, like GEN-7's Countdown `training` version:
  - SynLogic's header plus a SynLogic-style question rendered from `item["puzzle"]` with SynLogic's own template
    (`futoshiki_prompt.py`, Easy wording, X for blanks, 1-based constraints, `[[...]]` answer). SynLogic items
    and Reasoning Gym items get the same rendering, so home and away differ only in the puzzle.
  - Built at run time; no item file changes.
- Items: the pilot's 4x4 items, 100 per generator. 5x5 is optional.
- Models: synlogic-7b, qwen2.5-7b-instruct, qwen2.5-7b; 1 sample; max new tokens 16,384.
- Cost: synlogic-7b ~200 × 2,500 = 0.5M tokens (~15-30 min); cap 0.75 h per model, about $6 worst case for all
  three.
- Needs from eval: `parse.py` support for a `[[a b c d,...]]` grid inside `<answer>` (QUESTION for eval), or
  scoring with SynLogic's verifier.
- Success: the median response length rises to SynLogic's regime (hundreds to thousands of tokens, with
  `<think>`), and 4x4 accuracy on SynLogic items moves well above 10%. Then the home-vs-away comparison under
  this prompt is the one to report for Futoshiki. If accuracy stays near 10% under the model's own prompt, the
  low number is real and not a prompt artifact.

Suggested order: R2 first, because it is cheaper and answers the paper's question directly; then R1 as the
harness check.

### R2 as built (phase 2, GEN-8; not launched)

- Prompt version `synlogic` (`prompts.synlogic_prompt`):
  - SynLogic's header, `"\n\n"`, then `futoshiki_prompt.py`'s `ENGLISH_PROMPTS[0]` (the "Game rules:" variant)
    filled from `item["puzzle"]`.
  - The generator picks between two templates at random: 305 of the 600 training rows use this one, 295 the
    "Rules:" one, which differs only in the word "Game" and the wording of the solving tips. One fixed template keeps
    home and away identical.
  - Constraint lines are written as SynLogic's generator writes them (upper or left cell first, `<` or `>`), in
    row-major order.
  - A puzzle with no inequalities (4 of the 100 Reasoning Gym 4x4 items; never in SynLogic) gets `(none)`.
- Checked against SynLogic itself (tests/test_synlogic_prompt.py):
  - the template equals the clone's `ENGLISH_PROMPTS[0]`;
  - for each of our SynLogic items whose generator used the same template, our question equals the one SynLogic's
    generator wrote, line for line, apart from the order of the constraint lines;
  - for every item of both generators, reading the rendered text back gives the item's givens and inequalities, and
    the reference grid satisfies them.
- Models: `synlogic-7b-16k`, `qwen2.5-7b-instruct-16k`, `qwen2.5-7b-16k` (16,384 new tokens, max_model_len 18,432;
  every other setting as the pilot models). Responses go to `responses/<model>-16k/<stem>_synlogic.jsonl`.
- Items: the first 100 items of `items/futoshiki_synlogic_eval_pilot.jsonl` and of
  `items/futoshiki_reasoning_gym_eval_pilot.jsonl`. These are exactly the 4x4 cells (4,0) and (4,1), 50 each, so
  `--limit 100` selects them. 1 sample, as in the pilot.
- Launch, one model at a time (the launcher's manifest; `approved = false` until the lead approves):

```toml
[[run]]
id = "r2-synlogic-7b-16k"
model = "synlogic-7b-16k"
items = ["items/futoshiki_synlogic_eval_pilot.jsonl", "items/futoshiki_reasoning_gym_eval_pilot.jsonl"]
prompts = ["synlogic"]
limit = 100
batch_size = 200
cap_hours = 0.75
approved = false
# the same entry for qwen2.5-7b-instruct-16k and qwen2.5-7b-16k, with their own ids
```

- Cost per model: at most 0.75 h x $2.2 = $1.65 under the run's own deadline, plus the 10-minute backstop: about
  $2.0 worst case per model in `plan_runs.py`, $6 for all three.
- Scoring: `parse.py` reads the answer after the last `</think>`, and already accepts `[[a b c d,...]]` inside
  `<answer>` (tests in tests/test_synlogic_prompt.py). It has no format gate, unlike SynLogic's reward. Score the
  `-16k` models separately from the pilot models.

### R1 as built (phase 2, GEN-8; not launched)

- Data: `repro/synlogic_easy_val.jsonl`, the 270 SynLogic-Easy validation rows converted by
  `python repro_synlogic.py convert` from the dataset file at revision `bb4297b` (MIT license; source and sha256 in
  `repro/README.md`). Each row keeps the dataset's user message verbatim and its `game_data_str`. It is committed
  because only tracked files ship to Modal. It is not an item file and never goes into `items/`.
- Generation: the usual path, prompt version `native` (the dataset's message, in the model's chat template), with
  `--responses-subdir repro_synlogic`. Responses go to `responses/repro_synlogic/<model>/`, which `score.py` never
  reads. run_vllm.py, modal_app.py and plan_runs.py refuse `repro/` files without the sub-folder and `items/`
  files with it (CONTRACTS section 5).
- Scoring: `python repro_synlogic.py score` writes `results/repro_synlogic/` (scores.csv, per_task.csv,
  summary.md).
  - It uses SynLogic's own verifier for each of the 27 tasks. The task-to-verifier table is read from
    `task2verifier.py` without importing every verifier.
  - Three verifiers need `requirements-repro.txt` (math-verify, markdown).
  - The answer extraction is checked against `reward_example.py`'s own function.
  - Gated and ungated, avg@k with a 95% bootstrap interval over items.
  - The verdict uses the accepted criterion. It is given only when all 270 items have responses; a partial run says
    INCOMPLETE.
- Pipeline check: scoring each row's stored answer as a well-formed response gives 130 of 270 accepted. That is 10
  of 10 in 13 tasks, and 0 of 10 in the other 14. In the cases I looked at (e.g. Futoshiki), the 0s come from the
  stored answer's shape (a JSON list) differing from the format the verifier reads (`[[a b,c d]]`). So stored
  answers are not a usable ceiling, except where we have checked solvability (Futoshiki: 4 of 10).
- Launch (manifest entries; `approved = false` until the lead approves):

```toml
[[run]]
id = "r1-synlogic-7b-16k"
model = "synlogic-7b-16k"
items = ["repro/synlogic_easy_val.jsonl"]
prompts = ["native"]
samples = 4
responses_subdir = "repro_synlogic"
batch_size = 200
cap_hours = 2.0
approved = false

[[run]]
id = "r1-qwen2-5-7b-instruct-16k"
model = "qwen2.5-7b-instruct-16k"
items = ["repro/synlogic_easy_val.jsonl"]
prompts = ["native"]
samples = 4
responses_subdir = "repro_synlogic"
batch_size = 200
cap_hours = 1.0
approved = false
```

- Cost: as in section 6. `plan_runs.py` worst case (cap + 10 min) x $2.2 = $4.77 + $2.57 = $7.34. Expected $2-4.

## 7. Open points

- Evaluation sampling settings and whether evaluation used the format gate: not public. A mismatch on R1 could
  come from either; R1's two scorings bracket the format part.
- The paper's Figure 2 per-task values are not readable from the text. If a precise Futoshiki number is wanted,
  ask the authors or read it off the figure by hand (approximate).
- The unsolvable-puzzle problem may exist in other SynLogic tasks; only Futoshiki was checked.
- The checks in section 3 are `tools/audit_synlogic_futoshiki.py` (`--exhaustive` for the every-Latin-square check).
  Run on the training set and both validation splits, it reproduces every number above, and SynLogic's verifier
  agrees with our solver on all 620 boards.
