"""EVAL-5: the Futoshiki solution-count check in analyze.py recovers a planted effect.

Home puzzles with 2+ solutions are made exactly 20 points easier than unique ones for every model. The ease
check must find +20 for each model, while the DiD inside each group stays at its planted value (+30): an ease
effect shared by all models must not leak into the DiD. Cell (4, 0) has only 1 unique home item, so it must be
excluded and reported as such.
"""

import pandas as pd
import pytest

import analyze

N = 20
HOME, AWAY = "synlogic", "reasoning_gym"
# planted accuracy: (home unique, home multi, away), the same in every cell
PLAN = {
    "synlogic-7b": (0.60, 0.80, 0.30),  # exposed: home advantage 30 (unique) and 50 (multi)
    "qwen2.5-7b": (0.30, 0.50, 0.30),  # parent: 0 and 20
    "qwen2.5-7b-instruct": (0.40, 0.60, 0.40),  # broad: 0 and 20
}
CELLS = {(4, 1): (N, N), (5, 1): (N, N), (4, 0): (1, N - 1)}  # (unique, multi) home items


def scores(plan=PLAN, away_shift=None, skip=()):
    """away_shift: {cell: points added to every model's away accuracy}; skip: (model, group) pairs left out."""
    rows = []
    for (size, level), (n_unique, n_multi) in CELLS.items():
        region = analyze.items_region("futoshiki", size, level)
        groups = [("unique", HOME, 1, n_unique, 0), ("multi", HOME, 2, n_multi, 1), ("away", AWAY, 1, N, 2)]
        for name, gen, n_sol, count, col in groups:
            for model, accs in plan.items():
                if (model, name) in skip:
                    continue
                acc = accs[col] + (away_shift or {}).get((size, level), 0.0) * (name == "away")
                n_correct = round(acc * count)
                for i in range(count):
                    rows.append({
                        "model": model, "role": "?", "task": "futoshiki", "generator": gen,
                        "home_away": "home" if gen == HOME else "away", "region": region,
                        "size": size, "level": level, "prompt_version": "native",
                        "item_id": f"{name}-{size}-{level}-{i}", "sample": 0,
                        "correct": int(i < n_correct), "correct_lenient": int(i < n_correct),
                        "parse_status": "ok", "n_solutions": n_sol,
                    })
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def table():
    return pd.DataFrame(analyze.solution_count_analysis(scores(), reps=500, seed=0, margin=0.03))


def pick(table, analysis, model, cell="pooled", versus=""):
    size, level = ("pooled", "pooled") if cell == "pooled" else cell
    sel = table[(table["analysis"] == analysis) & (table["model"] == model)
                & (table["size"].astype(str) == str(size)) & (table["level"].astype(str) == str(level))
                & (table["versus"] == versus)]
    assert len(sel) == 1, (analysis, model, cell, versus)
    return sel.iloc[0]


def test_ease_check_recovers_the_planted_effect(table):
    for model, (u, m, _) in PLAN.items():
        r = pick(table, "ease", model)
        assert r.estimate == pytest.approx(m - u)
        assert r.ci_low <= m - u <= r.ci_high
        for cell in ((4, 1), (5, 1)):
            assert pick(table, "acc_unique", model, cell).estimate == pytest.approx(u)
            assert pick(table, "acc_multi", model, cell).estimate == pytest.approx(m)
            assert pick(table, "ease", model, cell).estimate == pytest.approx(m - u)


def test_home_advantage_and_did_by_group(table):
    for model, (u, m, a) in PLAN.items():
        assert pick(table, "ha_unique", model).estimate == pytest.approx(u - a)
        assert pick(table, "ha_multi", model).estimate == pytest.approx(m - a)
    exp = PLAN["synlogic-7b"]
    for versus in ("qwen2.5-7b", "qwen2.5-7b-instruct"):
        other = PLAN[versus]
        for group, col in (("unique", 0), ("multi", 1)):
            planted = (exp[col] - exp[2]) - (other[col] - other[2])
            assert planted == pytest.approx(0.30)
            r = pick(table, f"did_{group}", "synlogic-7b", versus=versus)
            assert r.estimate == pytest.approx(planted)
            assert r.ci_low <= planted <= r.ci_high
            assert r.verdict == "positive"


def test_small_cell_is_excluded_and_counted(table):
    rows = table[(table["analysis"] == "acc_unique") & (table["model"] == "synlogic-7b")]
    by_cell = {(r.size, r.level): r for r in rows.itertuples()}
    assert not by_cell[(4, 0)].eligible
    assert by_cell[(4, 0)].n_unique == 1 and by_cell[(4, 0)].n_multi == N - 1
    assert by_cell[(4, 1)].eligible and by_cell[(5, 1)].eligible
    assert not ((table["analysis"] == "ease") & (table["size"].astype(str) == "4")
                & (table["level"].astype(str) == "0")).any()
    pooled = pick(table, "ease", "synlogic-7b")
    assert (pooled.n_unique, pooled.n_multi, pooled.n_away) == (2 * N, 2 * N, 2 * N)


def test_summary_section(table):
    text = "\n".join(analyze.solution_summary(table.to_dict("records")))
    assert "secondary check, not a headline" in text
    assert "(4,1) 20/20, (5,1) 20/20" in text and "Excluded: (4,0) 1/19" in text
    assert "synlogic-7b (exposed): multi minus unique +20.0" in text
    assert "DiD unique: synlogic-7b vs qwen2.5-7b: +30.0" in text


# ---------------------------------------------------------------- EVAL-6 follow-ups (review EVAL-5)

AWAY_SHIFT = {(4, 1): 0.0, (5, 1): -0.20}  # away accuracy differs by cell


def test_each_group_is_compared_with_the_away_cell_of_its_own_size_and_level():
    t = pd.DataFrame(analyze.solution_count_analysis(scores(away_shift=AWAY_SHIFT), 300, 0, 0.03))
    for model, (u, m, a) in PLAN.items():
        per_cell = {}
        for cell, shift in AWAY_SHIFT.items():
            away = a + shift
            assert pick(t, "ha_unique", model, cell).estimate == pytest.approx(u - away)
            assert pick(t, "ha_multi", model, cell).estimate == pytest.approx(m - away)
            per_cell[cell] = u - away
        assert pick(t, "ha_unique", model).estimate == pytest.approx(sum(per_cell.values()) / 2)
    # the shift is the same for every model, so DiD is unchanged
    assert pick(t, "did_unique", "synlogic-7b", versus="qwen2.5-7b").estimate == pytest.approx(0.30)


def test_a_clone_of_the_parent_has_a_did_of_exactly_zero_in_every_draw():
    # the exposed model answers every item exactly like its parent: paired draws give DiD 0 in every rep
    plan = {"synlogic-7b": PLAN["qwen2.5-7b"], "qwen2.5-7b": PLAN["qwen2.5-7b"]}
    t = pd.DataFrame(analyze.solution_count_analysis(scores(plan=plan), 300, 0, 0.03))
    for group in ("unique", "multi"):
        for cell in ((4, 1), (5, 1), "pooled"):
            r = pick(t, f"did_{group}", "synlogic-7b", cell, versus="qwen2.5-7b")
            assert (r.estimate, r.ci_low, r.ci_high) == (0, 0, 0)
            assert r.verdict.startswith("equivalent to zero")


def test_a_model_without_data_in_a_group_gets_n_a():
    t = pd.DataFrame(analyze.solution_count_analysis(
        scores(skip={("qwen2.5-7b-instruct", "multi")}), 300, 0, 0.03))
    r = pick(t, "did_multi", "synlogic-7b", versus="qwen2.5-7b-instruct")
    assert pd.isna(r.estimate) and r.verdict == "n/a"
    assert pick(t, "did_unique", "synlogic-7b", versus="qwen2.5-7b-instruct").verdict == "positive"
    text = "\n".join(analyze.solution_summary(t.to_dict("records")))
    assert "DiD multi: synlogic-7b vs qwen2.5-7b-instruct: n/a [n/a, n/a] -> n/a" in text


def test_verdict_is_n_a_without_an_estimate():
    nan = float("nan")
    assert analyze.verdict(nan, [nan, nan], [nan, nan], 0.03) == "n/a"
    assert analyze.verdict(0.1, [nan, nan], [nan, nan], 0.03) == "n/a"
    assert analyze.verdict(0.1, [0.02, 0.18], [0.03, 0.17], 0.03) == "positive"


def test_summary_caveats(table):
    text = "\n".join(analyze.solution_summary(table.to_dict("records")))
    assert "Association only" in text
    assert "mix in-range ((4,1)) and beyond-range ((5,1)) cells" in text


def test_verdict_ignores_float_noise_at_zero():
    # countdown native, countdown-rl-3b vs qwen2.5-3b-instruct (six-model pilot): the 95% upper bound was
    # -3.4e-18, a float sum that is exactly 0, and was read as "negative"
    assert analyze.verdict(-0.16, [-0.32, -3.4e-18], [-0.29, -0.03], 0.03) == "inconclusive"
    assert analyze.verdict(0.16, [3.4e-18, 0.32], [0.03, 0.29], 0.03) == "inconclusive"
    assert analyze.verdict(0.0, [-0.04, 0.04], [-0.03 - 1e-17, 0.03 + 1e-17], 0.03).startswith("equivalent")
    assert analyze.verdict(-0.16, [-0.32, -0.001], [-0.29, -0.03], 0.03) == "negative"
