"""Builds the exact text each model sees.

Every generator and every model gets the same instruction wrapper and answer format, so a home
advantage cannot come from friendlier instructions. Two versions per item:
  native:    the generator's own puzzle text (answer-format lines removed) inside the shared wrapper
  canonical: the puzzle re-rendered from its canonical form, identical whichever generator made it
The difference between the two splits a home advantage into surface wording and puzzle structure.

A Futoshiki version, "synlogic" (GEN-8 R2), is SynLogic's own prompt format for every Futoshiki model and both
generators: SynLogic's training header, then the puzzle rendered with SynLogic's Futoshiki template, answer in
[[...]] (docs/repro_synlogic.md). It is built at run time from item["puzzle"] and is never a default.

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


# ---------------------------------------------------------------- "synlogic" prompt version (Futoshiki, GEN-8 R2)
# SynLogic at d8c527f. The header is the paper's training template (Figure 3), identical to the start of every
# prompt in SynLogic-Easy (train and validation), followed there by "\n\n" and the question. The question template is
# games/tasks/futoshiki/scripts/futoshiki_prompt.py ENGLISH_PROMPTS[0] (the "Game rules:" variant; the generator
# picks between two at random, 305 vs 295 of the 600 training rows), copied verbatim. Grid and constraint lines are
# written as futoshiki_generator.generate_prompt writes them: X for blanks, 1-based "(r,c) < (r,c)", each pair with
# the upper or left cell first. Lines are in row-major order of that first cell (SynLogic's own order is random).
SYNLOGIC_WRAPPER_VERSION = "s1"
SYNLOGIC_HEADER = (
    "Solve the following problem step by step. First, think about the reasoning process in the mind and then provide "
    "the answer. The reasoning process is enclosed within <think> </think> and the final answer is enclosed within "
    "<answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here</answer>."
)
SYNLOGIC_FUTOSHIKI_TEMPLATE = (
    "This is a {grid_size}x{grid_size} Futoshiki puzzle. Game rules:\n1. Fill in the n x n grid with numbers so that "
    "each row and column contains all numbers from 1 to n without repetition.\n2. There are inequality signs (greater "
    "than \">\" or less than \"<\") between certain squares in the grid. These inequality signs indicate the numerical "
    "relationship between two neighboring grids. For example, if a grid has a \">\" sign above it, then the number of "
    "that grid must be greater than the number of the grid above it.\n3. Some grids will give pre-filled numbers as "
    "hints.\n4. The questions are given as matrices and are accompanied by inequality constraints below in the form "
    "(row i, column j) > (row x, column y).\n\nCurrent puzzle:\n{grid}\n\nInequality constraints:\n{constraints}\n\n"
    "Please provide each element in order from left to right, and from top to bottom, with each element separated by "
    "a space and each row separated by a comma. Ensure that your final answer is wrapped in double square brackets."
    "\n\nFor example, if the answer is:\nA B C\nD E F\nG H I\n\nplease output [[A B C,D E F,G H I]].\n\nSolving "
    "tips:\n1. Analyze the inequality constraints to find possible number ranges.\n2. Use pre-filled numbers and "
    "inequality relationships to gradually deduce other positions.\n3. Remember that numbers cannot repeat in each "
    "row and column."
)


def synlogic_constraint_lines(puzzle):
    """SynLogic-style constraint lines for the canonical inequalities (a < b): the upper or left cell first."""
    lines = []
    for a, b in puzzle["lt"]:
        a, b = tuple(a), tuple(b)
        first, second = sorted((a, b))
        sign = "<" if first == a else ">"
        lines.append((first, second, f"({first[0] + 1},{first[1] + 1}) {sign} ({second[0] + 1},{second[1] + 1})"))
    return [line for _, _, line in sorted(lines)]


def synlogic_futoshiki_text(puzzle):
    n = puzzle["n"]
    grid = [["X"] * n for _ in range(n)]
    for r, c, v in puzzle["givens"]:
        grid[r][c] = str(v)
    return SYNLOGIC_FUTOSHIKI_TEMPLATE.format(
        grid_size=n,
        grid="\n".join(" ".join(row) for row in grid),
        # SynLogic always has inequalities; a Reasoning Gym puzzle may have none: say so, as the canonical text does
        constraints="\n".join(synlogic_constraint_lines(puzzle)) or "(none)",
    )


def synlogic_prompt(item):
    """The user message of the "synlogic" version: SynLogic's header, a blank line, the SynLogic-style question."""
    if item["task"] != "futoshiki":
        raise ValueError(f"the synlogic prompt exists only for Futoshiki, not {item['task']}")
    return SYNLOGIC_HEADER + "\n\n" + synlogic_futoshiki_text(item["puzzle"])
