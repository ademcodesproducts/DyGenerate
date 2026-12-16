# The "training" prompt version (Countdown diagnostic, GEN-7)

A secondary check, not the primary design. The question: does the exposed Countdown model
(`philschmid/qwen-2.5-3b-r1-countdown`) show a home advantage when it gets the exact prompt it was trained with,
which our shared wrapper does not give it? The shared wrapper (`native`, `canonical`) stays the main comparison.

## Source

The training prompt comes from `generate_r1_prompt` in philschmid's GRPO notebook, read on 2026-12-15 from the raw
file at the last commit that changed it (`59b37973074de90004d10e5ff636f98160c9743a`, 2025-02-01):
<https://github.com/philschmid/deep-learning-pytorch-huggingface/blob/59b37973074de90004d10e5ff636f98160c9743a/training/mini-deepseek-r1-aha-grpo.ipynb>

Verbatim (cell 6):

```python
# gemerate r1 prompt with a prefix for the model to already start with the thinking process
def generate_r1_prompt(numbers, target):
    r1_prefix = [{
        "role": "system",
        "content": "You are a helpful assistant. You first thinks about the reasoning process in the mind and then provides the user with the answer."
      },
      { 
        "role": "user",
        "content": f"Using the numbers {numbers}, create an equation that equals {target}. You can use basic arithmetic operations (+, -, *, /) and each number can only be used once. Show your work in <think> </think> tags. And return the final equation and answer in <answer> </answer> tags, for example <answer> (1 + 2) / 3 = 1 </answer>."
      },
      {
        "role": "assistant",
        "content": "Let me solve this step by step.\n<think>"
      }]
    return {"prompt": tokenizer.apply_chat_template(r1_prefix, tokenize=False, continue_final_message=True), "target": target}

# convert our dataset to the r1 prompt
dataset = dataset.map(lambda x: generate_r1_prompt(x["nums"], x["target"]))
```

- Dataset `Jiayi-Pan/Countdown-Tasks-3to4`; tokenizer `Qwen/Qwen2.5-3B-Instruct`. `nums` is a list of integers, so
  `{numbers}` prints as a Python list: `[47, 61, 62]`. The typo "thinks" is in the original and is kept.
- The rewards prepend `<think>` to the completion: the format reward wants
  `^<think>...</think>\n<answer>...</answer>$`, and the equation reward reads the first `<answer>(.*?)</answer>`,
  checks the numbers are used exactly once, then evaluates it. `max_completion_length=1024`.
- The model card's quick-start example uses a *different* user message ("one or multiple times", "Think step by step
  inside <think> tags", example without "= 1"); the system message and the prefill are the same. We use the
  notebook's text, the one the GRPO training mapped over the dataset. The notebook's distributed run (450 steps on
  4 H100s, the published weights) uses a separate script and recipe, not fetched here.

## Implementation

- `prompts.py`: `TRAINING_SYSTEM`, `TRAINING_USER`, `TRAINING_PREFILL` hold the text above;
  `training_prompt(item, tokenizer)` renders the model's chat template over [system, user] with
  `add_generation_prompt=True` and appends the prefill. It is built at run time from `item["puzzle"]` (numbers in
  item order, target), so no item file changes, and both generators' items get the same text.
- Checked once on the real tokenizers (transformers 5.22.2): for `philschmid/qwen-2.5-3b-r1-countdown` at revision
  `099c0f8` and for `Qwen/Qwen2.5-3B-Instruct`, this equals the notebook's `continue_final_message=True` rendering,
  byte for byte, and the two tokenizers agree (142 tokens for `[47, 61, 62]`, target 46). The rendered text is
  the expected string in `tests/test_training_prompt.py`.
- Only models with `"training_prompt": True` in `config.MODELS` take `--prompt training`: `countdown-rl-3b-4k`
  (4,096-token budget). `run_vllm.py`, `modal_app.py` and `plan_runs.py` refuse it for every other model before any
  GPU time. It is never a default prompt version.
- Response records hold only the generated text (after the prefill) and carry `"prefill"` and
  `wrapper_version: "t1"`; `run_log.jsonl` carries `prefill` and `prompt_source` (docs/CONTRACTS.md section 2).
- Scoring: `parse.py` reads after the last `</think>`, so a response that starts inside `<think>` (no opening tag)
  parses as usual, and the training answer format `(47 + 61) - 62 = 46` is accepted by the "=" rule. A response
  that never closes `<think>` is read whole, as for every model (CONTRACTS section 3).

## The run (not started; independent review first, the lead launches it)

Countdown pilot items, both generators (400 puzzles), model `countdown-rl-3b-4k`, prompt `training`, 1 sample:
about 400 answers, expected $0.15-0.30, cap $0.50.

Timing: the same model at 4,096 tokens took 60-74 s of generation per 200-answer file on the L40S (run_log of the
4k diagnostic, ~3,300-3,700 tok/s), so about 2.5 minutes of generation plus image start and model load.
`cap_hours = 0.15` (9 minutes) leaves room for both: at most 0.15 h x $2.2 = $0.33 under the run's own deadline.
`plan_runs.py` also counts Modal's 10-minute backstop timeout, so its worst case is (0.15 + 1/6) x 2.2 = $0.70, and
its `--budget` must be at least 0.70 even though the run should stop well under $0.50. As a manifest entry:

```toml
[[run]]
id = "cd-pilot-training-rl-3b-4k"
model = "countdown-rl-3b-4k"
items = ["items/countdown_tinyzero_eval_pilot.jsonl", "items/countdown_reasoning_gym_eval_pilot.jsonl"]
prompts = ["training"]
batch_size = 200
cap_hours = 0.15
approved = false
```

Responses go to `responses/countdown-rl-3b-4k/<item file stem>_training.jsonl`, next to that model's `native` and
`canonical` files from the 4k diagnostic; score them separately from the pilot models.
