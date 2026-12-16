"""EVAL-9: the truncation treatments in truncation.py recover planted values exactly."""

import json

import numpy as np
import pandas as pd
import pytest

import analyze
import truncation as T

N = 20
# per model and side: (correct, truncated) out of N in every in-range cell; truncated answers are never correct
PLAN = {
    ("countdown-rl-3b", "home"): (8, 6),
    ("countdown-rl-3b", "away"): (10, 0),
    ("qwen2.5-3b-instruct", "home"): (4, 2),
    ("qwen2.5-3b-instruct", "away"): (4, 2),
}


def scores():
    rows = []
    for (model, side), (n_ok, n_cut) in PLAN.items():
        gen = "tinyzero" if side == "home" else "reasoning_gym"
        role = "exposed" if model == "countdown-rl-3b" else "parent"
        for size in (3, 4):
            for i in range(N):
                status = "ok" if i < N - n_cut else "truncated"
                rows.append({"model": model, "role": role, "task": "countdown", "generator": gen, "home_away": side,
                             "region": "in_range", "size": size, "level": 0, "prompt_version": "native",
                             "item_id": f"{gen}-{size}-{i}", "sample": 0, "correct": int(i < n_ok),
                             "parse_status": status, "item_file": f"countdown_{gen}_eval_pilot.jsonl"})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def result():
    d = T.prepare(scores())
    return T.treatments(d, "countdown", reps=200, rng=np.random.default_rng(0), margin=0.03,
                        r_values=[("0.5", 0.5)])


def test_home_advantage_under_each_treatment(result):
    ha = {r["model"]: r for r in result[0]}
    e, c = ha["countdown-rl-3b"], ha["qwen2.5-3b-instruct"]
    assert e["a"] == pytest.approx(0.40 - 0.50)
    assert (e["b_low"], e["b_high"]) == (pytest.approx(0.40 - 0.50), pytest.approx(0.70 - 0.50))
    assert e["c"] == pytest.approx(8 / 14 - 0.50)  # accuracy among completed answers
    assert e["trunc_gap"] == pytest.approx(0.30)
    assert c["a"] == pytest.approx(0.0) and c["c"] == pytest.approx(0.0)
    assert (c["b_low"], c["b_high"]) == (pytest.approx(-0.10), pytest.approx(0.10))


def test_did_bounds_and_the_r_sensitivity_are_exact(result):
    (did,) = result[1]
    assert did["a"] == pytest.approx(-0.10)
    assert (did["b_low"], did["b_high"]) == (pytest.approx(-0.20), pytest.approx(0.30))
    assert did["b_ci_low"] <= did["b_low"] and did["b_ci_high"] >= did["b_high"]
    assert not did["b_sign_identified"]
    assert did["r_slope"] == pytest.approx(0.30)
    assert did["r_star"] == pytest.approx(1 / 3) and did["r_star_in_0_1"]
    assert did["did_r_0.5"] == pytest.approx(-0.10 + 0.5 * 0.30)


def test_mixed_home_advantage_equals_analyze_when_both_sides_use_one_outcome():
    d = T.prepare(scores())
    models = sorted(d.model.unique())
    mats = T.joint_matrices(d, models, ["lo"])
    point, _ = T.joint_bootstrap(mats, 10, np.random.default_rng(1))
    np.testing.assert_allclose(T.ha_mixed(point["lo"], point["lo"], "countdown"),
                               analyze.home_advantage(point["lo"], "countdown"))


def test_rows_with_no_completed_answer_are_kept_in_line():
    # an item truncated for every model must not shift the rows of the other outcomes
    d = T.prepare(scores())
    mats = T.joint_matrices(d, sorted(d.model.unique()), ["lo", "completed"])
    for key in mats["lo"]:
        assert mats["lo"][key].shape == mats["completed"][key].shape


def test_imputing_truncated_answers_from_the_4k_run():
    pilot = T.prepare(scores())
    diag = pilot.copy()
    diag["correct"] = 0
    diag.loc[diag.item_id == "tinyzero-3-19", "correct"] = 1  # one answer the pilot truncated is solved at 4k
    m = T.impute_from_4k(pilot, diag)
    row = m[(m.model == "countdown-rl-3b") & (m.item_id == "tinyzero-3-19")]
    assert row.d4k.iloc[0] == 1 and row.lo.iloc[0] == 0
    assert (m.d4k == m.lo).sum() == len(m) - 2  # the same item for both models changes, nothing else


@pytest.mark.parametrize("numbers, target, expected", [([2, 3], 6, 1), ([2, 2], 4, 2), ([2, 2], 1, 2),
                                                       ([1, 1], 3, 0), ([1, 2, 3, 4, 5], 15, None)])
def test_countdown_derivations(numbers, target, expected):
    assert T.countdown_derivations(numbers, target) == expected


def test_countdown_derivations_real_item():
    assert T.countdown_derivations([3, 7, 25], 100) >= 1  # (7 - 3) * 25


def test_wilson_interval():
    lo, hi = T.wilson(0, 100)
    assert lo == 0 and hi == pytest.approx(0.037, abs=0.001)
    lo, hi = T.wilson(23, 100)
    assert lo < 0.23 < hi


def test_logit_recovers_planted_coefficients():
    rng = np.random.default_rng(2)
    x = rng.normal(size=4000)
    X = np.column_stack([np.ones_like(x), x])
    y = (rng.random(4000) < 1 / (1 + np.exp(-(-1.0 + 0.8 * x)))).astype(float)
    beta, se = T.logit(X, y)
    assert beta == pytest.approx([-1.0, 0.8], abs=4 * se.max())


def test_budget_followup_flags_continuations(tmp_path):
    pilot = T.prepare(scores())
    diag = pilot.copy()
    diag["trunc"] = 0.0
    for model, suffix in (("countdown-rl-3b", ""), ("countdown-rl-3b", T.SUFFIX_4K)):
        folder = tmp_path / (model + suffix)
        folder.mkdir()
        lines = []
        for i in range(N):
            text = f"answer {i}" + (" continued" if suffix and i % 2 == 0 else "")
            if suffix and i % 2 == 1:
                text = "something else"
            lines.append(json.dumps({"item_id": f"tinyzero-3-{i}", "prompt_version": "native", "sample": 0,
                                     "text": text}))
        (folder / "countdown_tinyzero_eval_pilot_native.jsonl").write_text("\n".join(lines), encoding="utf-8")
    f = T.budget_followup(pilot[pilot.model == "countdown-rl-3b"], diag, tmp_path)
    home3 = f[(f.home_away == "home")]
    kinds = home3.groupby("kind").truncated_1k.sum().to_dict()
    # 6 truncated per home cell, 2 cells; only size-3 items have texts: items 14-19, even ones continue
    assert kinds["all"] == 12
    assert kinds["continuation"] == 3 and kinds["fresh sample"] == 9


def test_no_truncation_gap_gives_no_tipping_rate():
    plan = dict(PLAN)
    PLAN[("countdown-rl-3b", "home")] = (8, 0)  # no truncation anywhere for the exposed model, equal for parent
    try:
        d = T.prepare(scores())
    finally:
        PLAN.clear()
        PLAN.update(plan)
    (did,) = T.treatments(d, "countdown", 100, np.random.default_rng(0), 0.03, [("4k", 0.06)])[1]
    assert np.isnan(did["r_star"]) and not did["r_star_in_0_1"]
    assert "did_r_4k" not in did  # no -4k imputation in this data


@pytest.mark.parametrize("numbers, target, expected", [([1, 2, 3], 6, 7), ([2, 2], 4, 2), ([2, 3], 6, 1),
                                                       ([1, 1], 3, 0), ([1, 2, 3, 4, 5], 15, None)])
def test_countdown_distinct_solutions(numbers, target, expected):
    # [1, 2, 3] -> 6: 11 derivation sequences but 7 solutions up to commutativity and associativity of + and *
    assert T.countdown_distinct_solutions(numbers, target) == expected


def test_distinct_solutions_never_exceed_derivations():
    for numbers, target in (([3, 7, 25, 2], 50), ([1, 2, 3, 4], 10), ([5, 5, 5], 15)):
        assert 1 <= T.countdown_distinct_solutions(numbers, target) <= T.countdown_derivations(numbers, target)


def test_loop_detector():
    stuck = "Let me try: 25 * 4 - 7 = 93. Not it. " * 30
    assert T.is_loop(stuck)
    varied = "".join(f"Step {i}: try {i} * {i + 1} = {i * (i + 1)}, no. " for i in range(60))
    assert not T.is_loop(varied)
    assert not T.is_loop("short " * 10)  # shorter than the window
    assert not T.is_loop("x" * 50 + " " * 300)  # a blank passage is not a loop


def test_loop_counts_reads_only_truncated_answers(tmp_path):
    folder = tmp_path / "m"
    folder.mkdir()
    stuck = "again and again, the same line here. " * 30
    rows = [{"finish_reason": "length", "text": stuck}, {"finish_reason": "length", "text": "a" * 10},
            {"finish_reason": "stop", "text": stuck}]
    (folder / "countdown_x.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    c = T.loop_counts(tmp_path, ["m"])
    assert c.truncated.tolist() == [2] and c.loops.tolist() == [1]
