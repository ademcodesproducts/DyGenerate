"""EVAL-2: the parser against the output format each model in config.MODELS actually produces.

Every model gets the same instruction (prompts.py): reason, then the answer inside <answer> </answer> tags.
The formats below are what each model is known or likely to write instead or around that. Each block
says where the format comes from. Checked 2026-12-14:
  [lookups]   docs/lookups.md
  [synlogic]  huggingface.co/MiniMaxAI/SynLogic-7B: the card itself states no answer format; the
              "<think>...</think> <answer>[[...]]</answer>" training format is in [lookups], from the
              SynLogic dataset prompts
  [r1]        huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B, "Usage Recommendations": force the
              response to start with "<think>\\n" (so the output itself may lack the opening tag), and for
              math "put your final answer within \\boxed{}"; the model sometimes emits "<think>\\n\\n</think>"
  [mini-r1]   huggingface.co/philschmid/qwen-2.5-3b-r1-countdown (card sample:
              "<answer> 37 - 15 + 4 + 13 </answer>") and philschmid/deep-learning-pytorch-huggingface,
              training/mini-deepseek-r1-aha-grpo.ipynb (prompt example "<answer> (1 + 2) / 3 = 1 </answer>",
              prefill "Let me solve this step by step.\\n<think>", reward allows [\\d+\\-*/().\\s] only)
  [frame]     prompts.PLAIN_FRAME: base models continue "...User: {text}\\nAssistant:" with no stop
              string (run_vllm.py), so they often write the next "User:" turn themselves
  [observed]  no source: common habits of instruction-tuned models (Markdown, LaTeX, labels). These are
              guesses to be confirmed on the smoke responses.
Formats still not handled are listed in test_known_unhandled_formats.
"""

import pytest

import parse
from verify import check_countdown, check_futoshiki

GRID = [[1, 2, 3, 4], [3, 4, 1, 2], [2, 1, 4, 3], [4, 3, 2, 1]]
PUZZLE = {"n": 4, "givens": [[0, 0, 1]], "lt": [[[0, 1], [0, 2]]]}
ROWS = ["1 2 3 4", "3 4 1 2", "2 1 4 3", "4 3 2 1"]
LINES = "\n".join(ROWS)
NUMBERS, TARGET = [3, 7, 25], 100  # (7 - 3) * 25


def fut(text, finish="stop", **kw):
    return parse.parse("futoshiki", text, finish, n=4, **kw)


def cd(text, finish="stop", **kw):
    return parse.parse("countdown", text, finish, **kw)


def test_reference_data_is_right():
    assert check_futoshiki(PUZZLE, GRID) == 1
    assert check_countdown(NUMBERS, TARGET, "(7 - 3) * 25") == 1


# ---------------------------------------------------------------- synlogic-7b (exposed, chat)


@pytest.mark.parametrize(
    "answer",
    [
        "[[1 2 3 4,3 4 1 2,2 1 4 3,4 3 2 1]]",  # [lookups] the trained format
        "[[1,2,3,4],[3,4,1,2],[2,1,4,3],[4,3,2,1]]",  # [observed] list of lists
        "[[1, 2, 3, 4], [3, 4, 1, 2], [2, 1, 4, 3], [4, 3, 2, 1]]",
        '{"grid": [[1,2,3,4],[3,4,1,2],[2,1,4,3],[4,3,2,1]]}',  # [observed] JSON object
        "\n" + LINES + "\n",  # the format our wrapper asks for
    ],
)
def test_synlogic_trained_formats(answer):
    text = f"<think>\nRow 1 must start with 1...\n</think>\n<answer>{answer}</answer>"
    assert fut(text) == (GRID, "ok")


def test_synlogic_draft_inside_think_is_not_the_answer():
    # [lookups] format; rule from docs/CONTRACTS.md section 3: only blocks after the last </think> count
    draft = "<answer>[[4 3 2 1,1 2 3 4,3 4 1 2,2 1 4 3]]</answer>"
    final = "<answer>[[1 2 3 4,3 4 1 2,2 1 4 3,4 3 2 1]]</answer>"
    assert fut(f"<think>Try {draft}. No, row 1 breaks.</think> {final}") == (GRID, "ok")
    assert fut(f"<think>Try {draft}. No, row 1 breaks.</think> I am not sure.") == (
        None,
        "no_answer",
    )


def test_synlogic_cut_off_inside_think_keeps_a_complete_draft():
    # without </think> the old rule applies: a complete block before the cut is parsed, status truncated
    text = f"<think>Maybe <answer>[[1 2 3 4,3 4 1 2,2 1 4 3,4 3 2 1]]</answer>, let me check row 2"
    assert fut(text, "length") == (GRID, "truncated")


# ---------------------------------------------------------------- r1-distill-qwen-7b (broad, chat)


def test_r1_output_without_opening_think_tag():
    # [r1] the "<think>\n" prefix belongs to the prompt side, so the output starts mid-reasoning
    text = f"Okay, so I need to solve this 4x4 Futoshiki.\n...\n</think>\n\n<answer>\n{LINES}\n</answer>"
    assert fut(text) == (GRID, "ok")


def test_r1_empty_think():
    # [r1] "the model sometimes emits <think>\n\n</think>"
    assert fut(f"<think>\n\n</think>\n\n<answer>\n{LINES}\n</answer>") == (GRID, "ok")


def test_r1_mentions_answer_tags_while_thinking():
    text = (
        "I should put the grid inside <answer> tags at the end, like <answer>.\n</think>\n"
        f"<answer>\n{LINES}\n</answer>"
    )
    assert fut(text) == (GRID, "ok")


@pytest.mark.parametrize(
    "boxed",
    [
        "\\boxed{\\begin{array}{cccc} 1 & 2 & 3 & 4 \\\\ 3 & 4 & 1 & 2 \\\\ 2 & 1 & 4 & 3 \\\\ 4 & 3 & 2 & 1 \\end{array}}",
        "\\boxed{\\begin{pmatrix} 1 & 2 & 3 & 4 \\\\ 3 & 4 & 1 & 2 \\\\ 2 & 1 & 4 & 3 \\\\ 4 & 3 & 2 & 1 \\end{pmatrix}}",
        "\\boxed{\n" + LINES + "\n}",
    ],
)
def test_r1_boxed_only_is_flagged_and_parsed_for_lenient_score(boxed):
    # [r1] the card recommends \boxed{} for final answers; CONTRACTS section 3: status boxed_only
    text = f"...so the grid is complete.\n</think>\n\nThe solution is:\n\\[\n{boxed}\n\\]"
    assert fut(text) == (GRID, "boxed_only")


def test_r1_boxed_inside_answer_tags_is_an_answer():
    boxed = "\\boxed{\\begin{array}{cccc} 1 & 2 & 3 & 4 \\\\ 3 & 4 & 1 & 2 \\\\ 2 & 1 & 4 & 3 \\\\ 4 & 3 & 2 & 1 \\end{array}}"
    assert fut(f"</think>\n<answer>\n$${boxed}$$\n</answer>") == (GRID, "ok")
    assert fut(f"</think>\n<answer>The grid is {boxed}.</answer>") == (GRID, "ok")


def test_r1_boxed_draft_inside_think_does_not_count():
    text = "Maybe \\boxed{1234} works.\n</think>\nI could not finish."
    assert fut(text) == (None, "no_answer")


def test_r1_long_think_cut_off():
    # 16384-token budget (config.MODELS); a response cut inside <think> has no answer
    assert fut("Okay, let me try row 1 = 1 2 3 4, then " * 50, "length") == (None, "truncated")
    # a boxed answer in an unfinished response stays truncated
    assert fut("so \\boxed{1234 3412 2143 4321}, wait", "length") == (None, "truncated")


# ---------------------------------------------------------------- qwen2.5-7b and qwen2.5-3b (base, plain frame)


def test_base_model_next_turn_is_cut():
    # [frame] the base model answers, then writes the next turn of the conversation itself
    other = "<answer>\n4 3 2 1\n2 1 4 3\n3 4 1 2\n1 2 3 4\n</answer>"
    text = f" Let's fill row 1 first.\n<answer>\n{LINES}\n</answer>\nUser: Solve another one.\nAssistant: {other}"
    assert fut(text, "length", plain_frame=True) == (GRID, "ok")
    # without the cut the invented turn's answer would be read, and the row would look truncated
    assert fut(text, "length") == ([[4, 3, 2, 1], [2, 1, 4, 3], [3, 4, 1, 2], [1, 2, 3, 4]], "truncated")


def test_base_model_countdown_next_turn_is_cut():
    text = " <answer>(7 - 3) * 25</answer>\nUser: Using the numbers 1, 2, 3 make 6.\nAssistant: <answer>1 + 2 + 3</answer>"
    assert cd(text, plain_frame=True) == ("(7 - 3) * 25", "ok")


def test_base_model_rambles_to_the_limit_without_answering():
    assert fut(" The puzzle is hard. " * 100, "length", plain_frame=True) == (None, "truncated")


def test_base_model_grid_without_tags():
    # off in the main score; --fallback reads the last grid (report both if ever used)
    text = f" The answer is:\n{LINES}\n"
    assert fut(text, plain_frame=True) == (None, "no_answer")
    assert fut(text, plain_frame=True, fallback=True) == (GRID, "ok")


# ---------------------------------------------------------------- qwen2.5-7b-instruct (broad, chat)


@pytest.mark.parametrize(
    "answer",
    [
        f"\n```\n{LINES}\n```\n",  # [observed] Markdown code fence
        f"\n```text\n{LINES}\n```\n",  # fence with a language tag
        "\n" + "\n".join(f"Row {i + 1}: {r}" for i, r in enumerate(ROWS)) + "\n",  # [observed] row labels
        "\n| 1 | 2 | 3 | 4 |\n|---|---|---|---|\n| 3 | 4 | 1 | 2 |\n| 2 | 1 | 4 | 3 |\n| 4 | 3 | 2 | 1 |\n",
        "\n1 < 2 3 4\n3 4 1 2\n2 1 4 3\n4 3 2 1\n",  # inequality copied from the layout
        "1 2 3 4; 3 4 1 2; 2 1 4 3; 4 3 2 1",
        "\n1234\n3412\n2143\n4321\n",
    ],
)
def test_instruct_layouts(answer):
    assert fut(f"Step 1: ...\n\n**Final answer:**\n<answer>{answer}</answer>") == (GRID, "ok")


def test_answer_cut_off_mid_grid():
    assert fut("<answer>\n1 2 3 4\n3 4", "length") == (None, "truncated")


def test_wrong_size_grid_is_malformed():
    assert fut("<answer>\n1 2 3\n3 1 2\n2 3 1\n</answer>") == (None, "malformed")


# ---------------------------------------------------------------- countdown-rl-3b (exposed, chat)


def test_mini_r1_card_sample():
    # [mini-r1] the model card's own sample; it is a wrong answer (39, not 16), but well formed
    text = (
        "<think> We need to use the numbers 37, 15, 4, and 13 ... I got not any integer result as 16."
        "</think>\n<answer> 37 - 15 + 4 + 13 </answer>"
    )
    answer, status = cd(text)
    assert (answer, status) == ("37 - 15 + 4 + 13", "ok")
    assert check_countdown([4, 13, 15, 37], 16, answer) == 0


def test_mini_r1_prompt_example_with_equals_result():
    # [mini-r1] the training prompt's own example ends in "= 1"
    assert cd("</think>\n<answer> (1 + 2) / 3 = 1 </answer>") == ("(1 + 2) / 3", "ok")


@pytest.mark.parametrize("start", ["<think>", "Let me solve this step by step.\n<think>", ""])
def test_mini_r1_with_or_without_the_training_prefill(start):
    # [mini-r1] trained with the prefill; our harness sends the chat template without it
    text = f"{start} 25 times 4 is 100, and 7 - 3 = 4.</think>\n<answer> (7 - 3) * 25 </answer>"
    assert cd(text) == ("(7 - 3) * 25", "ok")


def test_mini_r1_cut_off():
    # 1024-token budget (config.MODELS)
    assert cd("<think> Let me try 25 * (7 - 3", "length") == (None, "truncated")
    assert cd("</think>\n<answer> (7 - 3) * ", "length") == (None, "truncated")


# ---------------------------------------------------------------- qwen2.5-3b-instruct, llama3.2-3b-instruct (chat)


@pytest.mark.parametrize(
    "answer",
    [
        "\\( (7 - 3) \\times 25 \\)",  # [observed] LaTeX operators
        "\\[ (7 - 3) \\times 25 \\]",
        "$(7 - 3) \\cdot 25$",
        "\\left(7 - 3\\right) \\times 25",
        "(7 − 3) × 25",  # Unicode minus and times
        "(7 - 3) x 25",
        "(7 - 3) * 25 = 100",
        "100 = (7 - 3) * 25",
        "\\boxed{(7 - 3) \\times 25}",
        "`(7 - 3) * 25`",
        "(7 - 3) * 25.",
    ],
)
def test_instruct_expression_variants(answer):
    expr, status = cd(f"Let's think step by step...\n<answer>{answer}</answer>")
    assert status == "ok" and check_countdown(NUMBERS, TARGET, expr) == 1, expr


def test_latex_fraction():
    answer, status = cd("<answer>\\frac{75}{3} + 7 - 3 \\times 2</answer>")
    assert status == "ok" and answer.replace(" ", "") == "(75)/(3)+7-3*2"


def test_instruct_boxed_only_countdown():
    answer, status = cd("So the expression is $\\boxed{(7 - 3) \\times 25}$.")
    assert status == "boxed_only" and check_countdown(NUMBERS, TARGET, answer) == 1


def test_chain_of_steps_is_malformed():
    # not one expression: a partial step must never be scored as the answer
    assert cd("<answer>7 - 3 = 4, 4 * 25 = 100</answer>") == (None, "malformed")


# ---------------------------------------------------------------- still not handled


@pytest.mark.parametrize(
    "task, text",
    [
        # [mini-r1] its training reward allowed "." in expressions; our checker takes integers only
        ("countdown", "<answer> (37 - 15) / 2.0 </answer>"),
        # a grid described in prose or as cell assignments
        ("futoshiki", "<answer>The first row is 1, 2, 3, 4 and the second row is 3, 4, 1, 2 ...</answer>"),
        ("futoshiki", "<answer>(1,1)=1, (1,2)=2, (1,3)=3, (1,4)=4, ...</answer>"),
    ],
)
def test_known_unhandled_formats(task, text):
    """Listed in READY EVAL-2. They score 0 with status malformed; revisit if the smoke run shows them."""
    assert parse.parse(task, text, "stop", n=4) == (None, "malformed")


# ---------------------------------------------------------------- EVAL-4 fixes (review BATCH-1)


@pytest.mark.parametrize("finish", ["length", "stop"])
def test_fallback_never_scores_a_boxed_answer(finish):
    # with --fallback, a \boxed{} answer must stay out of `correct`, whether or not the response was cut
    cut = finish == "length"
    answer, status = cd("so \\boxed{(7-3)*25}", finish, fallback=True)
    assert status == ("truncated" if cut else "boxed_only")
    assert answer is None if cut else answer == "(7-3)*25"  # boxed_only: lenient score only
    answer, status = fut(f"the grid is \\boxed{{\n{LINES}\n}}", finish, fallback=True)
    assert status == ("truncated" if cut else "boxed_only")
    assert answer is None if cut else answer == GRID


def test_fallback_still_reads_an_untagged_grid_next_to_a_box():
    text = f"Maybe \\boxed{{1234}}. Final:\n{LINES}"
    assert fut(text, "length", fallback=True) == (GRID, "truncated")


def test_reasoning_gym_layout_with_ascii_v_sign():
    # Reasoning Gym draws vertical signs as ∧/∨ on lines between the rows (items/futoshiki_reasoning_gym_*,
    # native_text); a model copying the layout in ASCII writes "^" and "v"
    for down in ("∨", "v"):
        layout = f"1   2 < 3   4\n^           {down}\n3   4   1   2\n        {down}\n2   1   4   3\n\n4   3   2   1"
        assert fut(f"<answer>\n{layout}\n</answer>") == (GRID, "ok"), down


@pytest.mark.parametrize("letters", ["V", "x", "vv and v"])
def test_only_the_letter_v_is_allowed_in_a_grid(letters):
    layout = f"1 2 3 4\n{letters}\n3 4 1 2\n2 1 4 3\n4 3 2 1"
    assert fut(f"<answer>\n{layout}\n</answer>") == (None, "malformed"), letters


@pytest.mark.parametrize(
    "answer",
    ["7 - 3 = 4, 4 * 25", "7 - 3 = 4, then 4 * 25", "(7 - 3) = 4 * 25"],
)
def test_single_equals_chain_is_malformed(answer):
    assert cd(f"<answer>{answer}</answer>") == (None, "malformed")


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("(7 - 3) * 25 = 100", "(7 - 3) * 25"),
        ("(7 - 3) * 25 = 100.", "(7 - 3) * 25"),
        ("100 = (7 - 3) * 25", "(7 - 3) * 25"),
        ("x = (7 - 3) * 25", "(7 - 3) * 25"),
        ("=(7 - 3) * 25", "(7 - 3) * 25"),
    ],
)
def test_one_equals_with_a_claimed_value_still_parses(answer, expected):
    assert cd(f"<answer>{answer}</answer>") == (expected, "ok")


# ---------------------------------------------------------------- EVAL-4 follow-up (review EVAL-4, A2 and A3)

CLAIMED_SIDES = [
    "(7 - 3) * 25 = 100 ✓", "(7 - 3) * 25 = 100!", "(7 - 3) * 25 = 100;", "(7 - 3) * 25 = 100 .",
    "(7 - 3) * 25 = 100.0", "(7 - 3) * 25 = +100", "(7 - 3) * 25 = (100)", "(7 - 3) * 25 = **100**",
    "(7 - 3) * 25 = 100 (target)", "(7 - 3) * 25 = 100 (correct)", "(7 - 3) * 25 = 100 points",
    "(7 - 3) * 25 = 100 \\checkmark", "(7 - 3) * 25 = 100 \\quad", "(7 - 3) * 25 = 100, which is the target",
    "(7 - 3) * 25 = 100\nEach number is used once.", "Target: 100 = (7 - 3) * 25",
]


@pytest.mark.parametrize("answer", CLAIMED_SIDES)
def test_expression_with_a_claimed_value_and_extra_text_scores(answer):
    expr, status = cd(f"<answer>{answer}</answer>")
    assert status == "ok" and check_countdown(NUMBERS, TARGET, expr) == 1, expr


@pytest.mark.parametrize(
    "answer",
    ["7 - 3 = 4, 4 * 25", "7 - 3 = 4, then 4 * 25", "(7 - 3) = 4 * 25", "4 * 25 = 100, with 4 from 7 - 3",
     "7 - 3 = 4, then 4 times 25", "(7-3)*25 = 4*25"],
)
def test_chains_stay_malformed(answer):
    assert cd(f"<answer>{answer}</answer>") == (None, "malformed")


@pytest.mark.parametrize("finish", ["stop", "length"])
def test_fallback_ignores_an_unclosed_box(finish):
    assert cd("so \\boxed{(7-3)*25", finish, fallback=True)[0] is None
    assert fut(f"so \\boxed{{\n{LINES}", finish, fallback=True)[0] is None


# ---------------------------------------------------------------- EVAL-6: from the first real pilot responses
# Trimmed from HARNESS_SHARED/responses/ (2026-12-15); the item and model are named on each case.


def test_real_nested_tag_mention_base_model():
    # qwen2.5-7b, futoshiki-reasoning_gym-e6162582227af6a5, canonical, 5x5: the prose mention opens the match
    text = (
        " 1 4 5\n5 1 4 3 2\n2 3 5 1 4\n4 5 3 2 1\n```\n\nFinal grid inside <answer> tags:\n"
        "<answer>\n1 4 2 5 3\n3 2 1 4 5\n5 1 4 3 2\n2 3 5 1 4\n4 5 3 2 1\n</answer>"
    )
    grid = [[1, 4, 2, 5, 3], [3, 2, 1, 4, 5], [5, 1, 4, 3, 2], [2, 3, 5, 1, 4], [4, 5, 3, 2, 1]]
    assert parse.parse("futoshiki", text, "stop", n=5, plain_frame=True) == (grid, "ok")


def test_real_nested_tag_mention_in_backticks_and_xml_fence():
    # qwen2.5-7b, futoshiki-reasoning_gym-bb09990bb8022622, canonical, 5x5
    text = (
        "\n1 2 4 3 5\n1 5 4 3 2\n```\n\nTherefore, the final grid inside `<answer>` tags is:\n```xml\n"
        "<answer>\n1 2 3 4 5\n5 2 3 4 1\n1 3 4 2 5\n1 2 4 3 5\n1 5 4 3 2\n</answer>"
    )
    answer, status = parse.parse("futoshiki", text, "stop", n=5, plain_frame=True)
    assert status == "ok" and answer[0] == [1, 2, 3, 4, 5] and len(answer) == 5


def test_real_nested_tag_with_a_wrong_row_count_stays_malformed():
    # qwen2.5-7b, futoshiki-reasoning_gym-6329b454b0d73727, native, 4x4: 7 rows for a 4x4 grid
    text = (
        "So, the final grid inside the `<answer>` tags is:\n\n```\n<answer>\n1 2 3 4\n3 2 4 1\n2 3 4 1\n"
        "4 3 2 1\n1 2 3 4\n3 2 4 1\n2 3 4 1\n</answer>"
    )
    assert fut(text, plain_frame=True) == (None, "malformed")


def test_real_unclosed_final_answer_closed_by_a_fence():
    # qwen2.5-7b-instruct, synlogic native, 4x4: a wrong grid, but plainly the model's final answer
    text = (
        "The exact final grid would be:\n```\n<answer>\n3 4 2 1\n4 1 2 3\n2 3 1 4\n1 2 4 3\n```\n\n"
        "This is the completed and verified solution."
    )
    assert fut(text) == ([[3, 4, 2, 1], [4, 1, 2, 3], [2, 3, 1, 4], [1, 2, 4, 3]], "ok")


@pytest.mark.parametrize(
    "text, finish, expected",
    [
        # qwen2.5-7b, three pilot rows: the response ends on a bare tag
        ("so the final answer is:\n\n<answer>", "stop", (None, "no_answer")),
        # qwen2.5-7b, synlogic canonical 7x7: cut by the token limit inside the answer
        ("<answer>\n1 2 3", "length", (None, "truncated")),
        # a complete-looking grid in a cut-off response is not taken either
        (f"<answer>\n{LINES}", "length", (None, "truncated")),
        # an unclosed mention after a closed answer does not replace it
        (f"<answer>\n{LINES}\n</answer>\nI used the <answer> tags as asked.", "stop", (GRID, "ok")),
        # text after the unclosed tag that is not a complete answer: the old rules apply
        ("<answer>\n1 2 3 4\n3 4 1 2\n```", "stop", (None, "no_answer")),
    ],
)
def test_unclosed_final_answer_is_taken_only_when_complete(text, finish, expected):
    assert fut(text, finish) == expected


def test_unclosed_final_answer_countdown():
    assert cd("</think>\n<answer> (7 - 3) * 25\n\nDone.") == ("(7 - 3) * 25", "ok")
    assert cd("<answer> (7 - 3) * 25 and that is it") == (None, "no_answer")


# review EVAL-6, attack 1: a later unclosed <answer> must never replace a closed answer
OTHER = "\n".join(["2 1 4 3", "4 3 2 1", "1 2 3 4", "3 4 1 2"])


@pytest.mark.parametrize(
    "text, expected",
    [
        ("<answer>(7 - 3) * 25</answer>\nI put it in <answer> 3 + 7 + 25", ("(7 - 3) * 25", "ok")),
        ("<answer>(7 - 3) * 25</answer>\nThe part inside <answer> 4 * 25 = 100 is correct.", ("(7 - 3) * 25", "ok")),
        ("<answer>3 + 7 + 25</answer>\nCorrection: <answer> (7 - 3) * 25", ("3 + 7 + 25", "ok")),  # wrong stays wrong
    ],
)
def test_unclosed_answer_never_overrides_a_closed_one_countdown(text, expected):
    assert cd(text) == expected


def test_unclosed_answer_never_overrides_a_closed_one_futoshiki():
    text = f"<answer>\n{LINES}\n</answer>\nFor clarity, the grid in <answer>\n{OTHER}"
    assert fut(text) == (GRID, "ok")


@pytest.mark.parametrize("gap", ["\n\n", " \n\n", "\n \n", "  \n\t\n"])
def test_whitespace_after_an_unclosed_tag_is_skipped(gap):
    # review EVAL-6, minor: "<answer>" + blank line + answer is read whether or not a space precedes the newline
    assert cd(f"So:\n<answer>{gap}(7 - 3) * 25") == ("(7 - 3) * 25", "ok")
