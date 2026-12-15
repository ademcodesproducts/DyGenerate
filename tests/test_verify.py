"""The checkers and the parser must be right before any model is scored with them."""

import copy

import parse
import solve
import verify
from verify import check_countdown, check_futoshiki, evaluate_expression, ExpressionError

import pytest

# A 4x4 puzzle and a hand-checked solution of it.
SOLUTION = [[1, 2, 3, 4],
            [3, 4, 1, 2],
            [2, 1, 4, 3],
            [4, 3, 2, 1]]
PUZZLE = {"n": 4, "givens": [[0, 0, 1], [1, 1, 4], [2, 2, 4], [3, 3, 1]],
          "lt": [[[0, 1], [0, 2]], [[2, 1], [2, 0]], [[3, 2], [3, 1]]]}


def test_futoshiki_solution_passes():
    assert check_futoshiki(PUZZLE, SOLUTION) == 1


def test_futoshiki_repeat_in_row_fails():
    g = copy.deepcopy(SOLUTION)
    g[0][3] = 3
    assert check_futoshiki(PUZZLE, g) == 0


def test_futoshiki_repeat_in_column_fails():
    # every row is a permutation, but every column repeats one number
    assert check_futoshiki({"n": 4, "givens": [], "lt": []}, [SOLUTION[0][:] for _ in range(4)]) == 0


def test_futoshiki_wrong_given_fails():
    puzzle = dict(PUZZLE, givens=PUZZLE["givens"] + [[0, 1, 3]])
    assert check_futoshiki(puzzle, SOLUTION) == 0


def test_futoshiki_broken_inequality_fails():
    puzzle = dict(PUZZLE, lt=PUZZLE["lt"] + [[[0, 3], [0, 2]]])   # 4 < 3 is false
    assert check_futoshiki(puzzle, SOLUTION) == 0


def test_futoshiki_wrong_size_fails():
    assert check_futoshiki(PUZZLE, [row[:3] for row in SOLUTION[:3]]) == 0
    assert check_futoshiki(PUZZLE, SOLUTION + [[1, 2, 3, 4]]) == 0
    assert check_futoshiki(PUZZLE, None) == 0


def test_futoshiki_solver_agrees():
    count, first = solve.solve_futoshiki(PUZZLE, limit=2)
    assert count >= 1 and check_futoshiki(PUZZLE, first) == 1


def test_countdown_correct_passes():
    assert check_countdown([25, 3, 7], 100, "(7 - 3) * 25") == 1


def test_countdown_number_twice_fails():
    assert check_countdown([25, 3, 7], 100, "(7 - 3) * 25 + 3 - 3") == 0
    assert check_countdown([25, 3, 7], 100, "(7 - 3) * 25 + 3 - 3", use_all=False) == 0


def test_countdown_number_not_given_fails():
    assert check_countdown([25, 3, 7], 100, "4 * 25") == 0


def test_countdown_missing_number_fails_under_use_all():
    assert check_countdown([25, 4, 7], 100, "4 * 25", use_all=True) == 0
    assert check_countdown([25, 4, 7], 100, "4 * 25", use_all=False) == 1


def test_countdown_misses_target_fails():
    assert check_countdown([25, 3, 7], 100, "(7 + 3) * 25") == 0


def test_countdown_division_is_exact():
    assert check_countdown([7, 2, 1], 3, "7 / 2 - 1") == 0        # 2.5, not 3
    assert check_countdown([7, 2, 1], 4, "(7 + 1) / 2") == 1
    assert check_countdown([1, 3, 3], 1, "(1 / 3) * 3") == 1       # exact fractions, no float error


@pytest.mark.parametrize("expr", ["__import__('os')", "2 ** 3", "7 % 2", "1e3", "3.5 + 1", "abs(-3)", "", "(1 + 2"])
def test_countdown_unsafe_or_bad_input_rejected(expr):
    assert check_countdown([1, 2, 3], 6, expr) == 0


def test_expression_parser_raises_on_letters():
    with pytest.raises(ExpressionError):
        evaluate_expression("1 + x")


def test_parser_takes_last_answer_block():
    text = "<answer>1 2\n2 1</answer> wait, no: <answer>\n2 1\n1 2\n</answer>"
    assert parse.parse("futoshiki", text, "stop", n=2) == ([[2, 1], [1, 2]], "ok")


def test_parser_statuses():
    assert parse.parse("countdown", "thinking...", "length") == (None, "truncated")
    assert parse.parse("countdown", "I think it is 5", "stop") == (None, "no_answer")
    assert parse.parse("countdown", "<answer>five</answer>", "stop") == (None, "malformed")
    assert parse.parse("futoshiki", "<answer>1 2 3</answer>", "stop", n=2) == (None, "malformed")


def test_parser_normalises_countdown_symbols():
    assert parse.parse("countdown", "<answer>(7 − 3) × 25 = 100</answer>", "stop") == ("(7 - 3) * 25", "ok")


def test_parser_tolerates_commas_and_one_line_grids():
    assert parse.parse("futoshiki", "<answer>1, 2\n2, 1</answer>", "stop", n=2)[0] == [[1, 2], [2, 1]]
    assert parse.parse("futoshiki", "<answer>1 2, 2 1</answer>", "stop", n=2)[0] == [[1, 2], [2, 1]]
    assert parse.parse("futoshiki", "<answer>[[1 2,2 1]]</answer>", "stop", n=2)[0] == [[1, 2], [2, 1]]   # SynLogic's trained format


def test_parser_fallback_is_off_by_default():
    text = "the answer is (7 - 3) * 25"
    assert parse.parse("countdown", text, "stop") == (None, "no_answer")
    assert parse.parse("countdown", text, "stop", fallback=True) == ("(7 - 3) * 25", "ok")


def test_cross_check_tallies_reference_and_broken_answers():
    """cross_check's bookkeeping, with stand-in verifiers (the real ones run in WSL: docs/crosscheck_pilot.md)."""
    from verify import cross_check

    fut = {"id": "f1", "task": "futoshiki", "generator": "synlogic", "puzzle": PUZZLE, "answer": SOLUTION}
    cd = {"id": "c1", "task": "countdown", "generator": "tinyzero",
          "puzzle": {"numbers": [3, 7, 25], "target": 100}, "answer": "(7 - 3) * 25"}
    agree = lambda item, ans: verify.check_item(item, ans)
    always_right = lambda item, ans: 1
    dis, checked, tally = cross_check(
        [fut, cd], per_generator=None,
        verifiers={("futoshiki", "synlogic"): agree, ("countdown", "tinyzero"): always_right},
    )
    assert checked == {("futoshiki", "synlogic"): 4, ("countdown", "tinyzero"): 4}
    assert tally[("futoshiki", "synlogic")][("reference", 1, 1)] == 1
    assert sum(n for (kind, o, t), n in tally[("futoshiki", "synlogic")].items() if o != t) == 0
    cd_tally = tally[("countdown", "tinyzero")]
    assert cd_tally[("reference", 1, 1)] == 1
    wrong = [d for d in dis if d["generator"] == "tinyzero"]
    assert len(wrong) == cd_tally[("broken", 0, 1)] >= 1
    assert all(d["kind"] == "broken" and d["ours"] == 0 and d["theirs"] == 1 for d in wrong)


# Edge cases the deliberately broken answers in cross_check never produce, through our checker and both
# Countdown generators' verifiers (docs/crosscheck_pilot.md). Needs reasoning-gym and external/TinyZero (WSL).
COUNTDOWN_PROBES = [
    # (numbers, target, expression, ours, reasoning_gym, tinyzero)
    ([2, 3, 7, 25], 100, "(7 - 3) * 25", 0, 0, 0),  # a subset of the numbers
    ([3, 4, 6], 8, "6 / (3 / 4)", 1, 1, 1),  # fractional intermediate
    ([3, 7, 9], 21, "7 / 3 * 9", 1, 1, 1),  # fractional intermediate, inexact in float
    ([3, 7, 25], 172, "-3 + 7 * 25", 1, 1, 1),  # unary minus
    ([3, 3, 5], 5, "5 / (3 - 3)", 0, 0, 0),  # division by zero
    ([3, 7, 25], 100, "(7 - 3) * 25 + 3 - 3", 0, 0, 0),  # a number used twice
    ([2, 3, 5], 2, "5 / 2", 0, 0, 0),  # non-integer value
    ([3, 7, 25], 100, "((7) - (3)) * (25)", 1, 1, 1),
    # Known difference: both generators' verifiers hand the text to Python eval / SymPy, which reject the
    # literal "07"; ours reads it as 7. Same on home and away, so it cannot create a home advantage.
    ([3, 7, 25], 100, "(07 - 3) * 25", 1, 0, 0),
]


@pytest.mark.parametrize("numbers, target, expr, ours, rg, tz", COUNTDOWN_PROBES)
def test_countdown_probes_against_generator_verifiers(numbers, target, expr, ours, rg, tz):
    import config
    import verify as v

    pytest.importorskip("reasoning_gym")
    if not (config.TINYZERO_DIR / "verl" / "utils" / "reward_score" / "countdown.py").exists():
        pytest.skip("external/TinyZero is not cloned (docs/crosscheck_pilot.md says which commit)")
    item = {"task": "countdown", "puzzle": {"numbers": sorted(numbers), "target": target},
            "native": {"metadata": {"numbers": numbers, "target": target}}}
    got = (v.check_item(item, expr), v._rg_verifier("countdown")(item, expr), v._tinyzero_verifier()(item, expr))
    assert got == (ours, rg, tz)
