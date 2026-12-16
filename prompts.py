"""Builds the exact text each model sees.

Every generator and every model gets the same instruction wrapper and answer format, so a home
advantage cannot come from friendlier instructions. Two versions per item:
  native:    the generator's own puzzle text (answer-format lines removed) inside the shared wrapper
  canonical: the puzzle re-rendered from its canonical form, identical whichever generator made it
The difference between the two splits a home advantage into surface wording and puzzle structure.

A third version, "training", is a diagnostic for Countdown only: the exposed model's own training prompt (system
message, user message, assistant prefill), built at run time from item["puzzle"]. Only models with
"training_prompt": True in config.MODELS may use it (docs/training_prompt.md).
"""

WRAPPER_VERSION = "w1"

FUTOSHIKI_WRAPPER = """{puzzle}

Solve the puzzle. Think it through step by step, then give your final grid inside <answer> </answer> tags as {n} lines of {n} space-separated numbers. For example, a solved 3x3 grid would be written:
<answer>
1 2 3
3 1 2
2 3 1
</answer>"""

COUNTDOWN_WRAPPER = """{puzzle}

Use every given number exactly once, with only + - * / and parentheses. Think it through step by step, then give one expression inside <answer> </answer> tags, without "=" or the target. For example: <answer>(1 + 2) * 3</answer>"""

# Base models (the parents) get the same text inside one plain conversation frame, ending where the
# model's turn starts. The same frame for every base model; no system prompts anywhere.
PLAIN_FRAME = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves it.\n"
    "User: {text}\nAssistant:"
)


def canonical_futoshiki_text(puzzle):
    n = puzzle["n"]
    grid = [["_"] * n for _ in range(n)]
    for r, c, v in puzzle["givens"]:
        grid[r][c] = str(v)
    rows = "\n".join(" ".join(row) for row in grid)
    if puzzle["lt"]:
        lines = "\n".join(
            f"(row {a[0] + 1}, column {a[1] + 1}) < (row {b[0] + 1}, column {b[1] + 1})"
            for a, b in puzzle["lt"]
        )
    else:
        lines = "(none)"
    return (
        f"This is a {n}x{n} Futoshiki puzzle. Fill the grid so that every row and every column contains "
        f"each number from 1 to {n} exactly once. Some cells are given; blanks are shown as _. "
        f"Every inequality below must also hold. Rows and columns are numbered from 1, starting top left.\n\n"
        f"Grid:\n{rows}\n\nInequalities:\n{lines}"
    )


def canonical_countdown_text(puzzle):
    numbers = ", ".join(str(x) for x in puzzle["numbers"])
    return f"Numbers: {numbers}\nTarget: {puzzle['target']}\nCombine the numbers to reach the target exactly."


def wrap(task, puzzle_text, puzzle):
    if task == "futoshiki":
        return FUTOSHIKI_WRAPPER.format(puzzle=puzzle_text, n=puzzle["n"])
    if task == "countdown":
        return COUNTDOWN_WRAPPER.format(puzzle=puzzle_text)
    raise ValueError(task)


def build_prompts(item):
    """Fill prompt_native and prompt_canonical on an item (the user-message text, before model formatting)."""
    task, puzzle = item["task"], item["puzzle"]
    canonical = (
        canonical_futoshiki_text(puzzle)
        if task == "futoshiki"
        else canonical_countdown_text(puzzle)
    )
    item["prompt_native"] = wrap(task, item["native_text"], puzzle)
    item["prompt_canonical"] = wrap(task, canonical, puzzle)
    item["wrapper_version"] = WRAPPER_VERSION
    return item


def format_for_model(text, model_cfg, tokenizer=None):
    """Chat models: the model's own chat template around one user message. Base models: the plain frame."""
    if model_cfg["format"] == "chat":
        messages = [{"role": "user", "content": text}]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return PLAIN_FRAME.format(text=text)


# ---------------------------------------------------------------- "training" prompt version (diagnostic, GEN-7)
# Copied character for character from generate_r1_prompt in the script that trained the published weights
# (docs/training_prompt.md): github.com/philschmid/deep-learning-pytorch-huggingface, training/scripts/run_r1_grpo.py
# at commit 4a7cc932a9fdaadb89aa934221de59097228a640 (its only commit; unchanged on main), recipe
# training/receipes/grpo-qwen-2.5-3b-deepseek-r1-countdown.yaml (450 steps, a checkpoint every 25, no LoRA). The
# notebook's 100-step demo uses a different user message; that is not the prompt the weights were trained with.
# {numbers} is a Python list printed as such ("[47, 61, 62]"). The typo "thinks" is in the original.
TRAINING_WRAPPER_VERSION = "t1"
TRAINING_SOURCE = (
    "https://github.com/philschmid/deep-learning-pytorch-huggingface/blob/"
    "4a7cc932a9fdaadb89aa934221de59097228a640/training/scripts/run_r1_grpo.py"
)
TRAINING_SYSTEM = (
    "You are a helpful assistant. You first thinks about the reasoning process in the mind and then provides the "
    "user with the answer."
)
TRAINING_USER = (
    "Using the numbers {numbers}, create an equation that equals {target}. You can use basic arithmetic operations "
    "(+, -, *, /) one or multiple times but each number can only be used once. Show your work in <think> </think> "
    "tags. And return the final equation in <answer> </answer> tags, for example <answer> (1 + 2) / 3 </answer>. "
    "Think step by step inside <think> tags."
)
TRAINING_PREFILL = "Let me solve this step by step.\n<think>"


def training_messages(item):
    """System and user messages of the training prompt for a Countdown item (the prefill is not a message here)."""
    if item["task"] != "countdown":
        raise ValueError(f"the training prompt exists only for Countdown, not {item['task']}")
    puzzle = item["puzzle"]
    numbers = [int(x) for x in puzzle["numbers"]]  # a list of ints prints as "[47, 61, 62]", as in training
    return [
        {"role": "system", "content": TRAINING_SYSTEM},
        {"role": "user", "content": TRAINING_USER.format(numbers=numbers, target=int(puzzle["target"]))},
    ]


def training_prompt(item, tokenizer):
    """The model's chat template over [system, user] with the generation prompt, then the prefill appended. For the
    Qwen2.5 template this equals the script's apply_chat_template([system, user, assistant prefill],
    continue_final_message=True), checked on the real tokenizers (docs/training_prompt.md)."""
    rendered = tokenizer.apply_chat_template(training_messages(item), tokenize=False, add_generation_prompt=True)
    return rendered + TRAINING_PREFILL
