# The "training" prompt version (Countdown diagnostic, GEN-7)

A secondary check, not the primary design. The question: does the exposed Countdown model
(`philschmid/qwen-2.5-3b-r1-countdown`) show a home advantage when it gets the exact prompt it was trained with,
which our shared wrapper does not give it? The shared wrapper (`native`, `canonical`) stays the main comparison.

## Source: the training script, not the notebook

The published weights were trained by `training/scripts/run_r1_grpo.py` with the recipe
`training/receipes/grpo-qwen-2.5-3b-deepseek-r1-countdown.yaml`. Both were added in commit
`4a7cc932a9fdaadb89aa934221de59097228a640` (2025-01-30), the script's only commit; it is byte-identical on main.
The recipe matches the published model:
- `model_name_or_path: Qwen/Qwen2.5-3B-Instruct`, `output_dir: runs/qwen-2.5-3b-r1-countdown` with
  `push_to_hub: true`;
- `max_steps: 450`, `save_steps: 25` (our checkpoint list), "No LoRA is used here";
- `num_generations: 8`, `max_prompt_length: 256`, `max_completion_length: 1024`.

The notebook (`training/mini-deepseek-r1-aha-grpo.ipynb`) is a 100-step LoRA demo whose user message differs. Its
section on distributed training points to this script for the full run. The model card's quick-start uses the
script's wording. Reviewed in reviews/GEN-7.md; read from the raw files on 2026-12-16:
<https://github.com/philschmid/deep-learning-pytorch-huggingface/blob/4a7cc932a9fdaadb89aa934221de59097228a640/training/scripts/run_r1_grpo.py>

Verbatim (`run_r1_grpo.py`, lines 180-196):

```python
    def generate_r1_prompt(numbers, target):
        r1_prefix = [{
            "role": "system",
            "content": "You are a helpful assistant. You first thinks about the reasoning process in the mind and then provides the user with the answer."
          },
          { 
            "role": "user",
            "content": f"Using the numbers {numbers}, create an equation that equals {target}. You can use basic arithmetic operations (+, -, *, /) one or multiple times but each number can only be used once. Show your work in <think> </think> tags. And return the final equation in <answer> </answer> tags, for example <answer> (1 + 2) / 3 </answer>. Think step by step inside <think> tags."
          },
          {
            "role": "assistant",
            "content": "Let me solve this step by step.\n<think>"
          }]
        return {"prompt": tokenizer.apply_chat_template(r1_prefix, tokenize=False, continue_final_message=True), "target": target, "nums": numbers}

    # convert our dataset to the r1 prompt
    dataset = dataset.map(lambda x: generate_r1_prompt(x["nums"], x["target"]))
```

- Compared with the notebook, the system message, the prefill and the construction (`continue_final_message=True`)
  are the same; only the user message differs. The tokenizer is the recipe's model, `Qwen/Qwen2.5-3B-Instruct`.
  `nums` is a list of integers, so `{numbers}` prints as a Python list: `[47, 61, 62]`. The typo "thinks" is in
  the original and is kept.
- The rewards (same as the notebook's) prepend `<think>` to the completion. The format reward wants
  `^<think>...</think>\n<answer>...</answer>$`. The equation reward reads the first `<answer>(.*?)</answer>`,
  checks that the numbers are used exactly once, then evaluates the expression.

## Implementation

- `prompts.py`: `TRAINING_SYSTEM`, `TRAINING_USER`, `TRAINING_PREFILL` hold the text above, `TRAINING_SOURCE`
  the script URL. `training_prompt(item, tokenizer)` renders the model's chat template over [system, user] with
  `add_generation_prompt=True` and appends the prefill. It is built at run time from `item["puzzle"]` (numbers in
  item order, target), so no item file changes, and both generators' items get the same text.
- Checked once on the real tokenizers (transformers 5.22.2): `philschmid/qwen-2.5-3b-r1-countdown` at revision
  `099c0f8`, and `Qwen/Qwen2.5-3B-Instruct`. On both, this equals the script's `continue_final_message=True`
  rendering byte for byte, and the two tokenizers agree: 151 tokens for `[47, 61, 62]`, target 46. The rendered
  text is the expected string in `tests/test_training_prompt.py`.
- Only models with `"training_prompt": True` (exactly `True`) in `config.MODELS` take `--prompt training`; today
  that is `countdown-rl-3b-4k` (4,096-token budget). `run_vllm.py`, `modal_app.py` and `plan_runs.py` refuse it
  for every other model before any GPU time. It is never a default prompt version.
- Response records hold only the generated text (after the prefill) and carry `"prefill"` and
  `wrapper_version: "t1"`. `run_log.jsonl` carries `prefill` and `prompt_source` (docs/CONTRACTS.md section 2).
- Scoring: `parse.py` reads after the last `</think>`, so a response that starts inside `<think>` (no opening tag)
  parses as usual. An answer with "= target", as in the notebook's example, is accepted by the "=" rule. A response
  that never closes `<think>` is read whole, as for every model (CONTRACTS section 3).

## The run (not started; independent review first, the lead launches it)

Countdown pilot items, both generators (400 puzzles), model `countdown-rl-3b-4k`, prompt `training`, 1 sample:
about 400 answers, expected $0.15-0.30.

Timing: the same model at 4,096 tokens took 60-74 s of generation per 200-answer file on the L40S (run_log of the
4k diagnostic, ~3,300-3,700 tok/s). So this run needs about 2.5 minutes of generation, plus image start and model
load. With `cap_hours = 0.15` (9 minutes), the run's own deadline stops it at 0.15 h x $2.2 = **$0.33** at most.
`plan_runs.py` also counts Modal's 10-minute backstop timeout, so its worst case is (0.15 + 1/6) x 2.2 =
**$0.70**, and its `--budget` must be at least 0.70. As a manifest entry:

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
