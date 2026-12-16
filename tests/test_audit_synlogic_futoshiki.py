"""tools/audit_synlogic_futoshiki.py on tiny hand-made SynLogic rows (needs the SynLogic clone, no network)."""

import pytest

import prompts
from tools import audit_synlogic_futoshiki as audit


def row(n, prefilled, constraints, answer):
    """A SynLogic-style game_data dict: question rendered as SynLogic writes it, metadata as its generator stores it.
    prefilled: {(r, c): value}; constraints: [((r, c), (r, c), sign)] with 0-based cells."""
    lt = [[list(a), list(b)] if s == "<" else [list(b), list(a)] for a, b, s in constraints]
    puzzle = {"n": n, "givens": [[r, c, v] for (r, c), v in prefilled.items()], "lt": lt}
    return {
        "question": prompts.synlogic_futoshiki_text(puzzle),
        "answer": answer,
        "difficulty": 1,
        "metadata": {"grid_size": n, "prefilled_coords": [list(k) for k in prefilled],
                     "constraints": [[list(a), list(b), s] for a, b, s in constraints]},
    }


@pytest.fixture(scope="module")
def accepts():
    return audit.synlogic_verifier()


def test_latin_square_counts():
    assert sum(1 for _ in audit.latin_squares(3)) == 12
    assert sum(1 for _ in audit.latin_squares(4)) == 576


def test_unsolvable_puzzle(accepts):
    # (1,1) is given as 1 and must be greater than (1,2): nothing works. The stored grid breaks the constraint.
    game = row(3, {(0, 0): 1}, [((0, 0), (0, 1), ">")], [[1, 2, 3], [2, 3, 1], [3, 1, 2]])
    r = audit.audit_row(game, accepts, exhaustive=True)
    assert (r["solutions"], r["verifier_accepts"], r["stored_ok"]) == (0, 0, False)


def test_multi_solution_puzzle_and_stored_answer(accepts):
    # 3x3 with (1,1) = 1 and (1,2) < (1,3): the first row is 1 2 3, and the rest can be completed in 2 ways.
    game = row(3, {(0, 0): 1}, [((0, 1), (0, 2), "<")], [[1, 2, 3], [2, 3, 1], [3, 1, 2]])
    r = audit.audit_row(game, accepts, exhaustive=True)
    assert r["solutions"] == r["verifier_accepts"] == 2
    assert r["stored_ok"] is True
    assert audit.label(r["solutions"], 1000) == "multiple"


def test_summary_counts(accepts):
    games = [row(3, {(0, 0): 1}, [((0, 0), (0, 1), ">")], [[1, 2, 3], [2, 3, 1], [3, 1, 2]]),
             row(3, {(0, 0): 1}, [((0, 1), (0, 2), "<")], [[1, 2, 3], [2, 3, 1], [3, 1, 2]])]
    text = audit.summarize([audit.audit_row(g, accepts, exhaustive=True) for g in games], 1000)
    assert "unsolvable: 1 / 2" in text and "accepted by SynLogic's verifier: 1 / 2" in text
    assert "disagree on 0" in text
