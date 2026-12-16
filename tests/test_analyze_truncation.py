"""EVAL-10: the truncation checks in analyze.py (truncation.csv, the added did.csv columns)."""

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
REPS = 300


def answers():
    rows = []
    for (model, side), (n_ok, n_cut) in PLAN.items():
        gen = "tinyzero" if side == "home" else "reasoning_gym"
        role = "exposed" if model == "countdown-rl-3b" else "parent"
        for size in (3, 4):
            for i in range(N):
                rows.append({"model": model, "role": role, "task": "countdown", "generator": gen, "home_away": side,
                             "region": "in_range", "size": size, "level": 0, "prompt_version": "native",
                             "item_id": f"{gen}-{size}-{i}", "sample": 0, "correct": int(i < n_ok),
                             "parse_status": "truncated" if i >= N - n_cut else "ok"})
    return pd.DataFrame(rows)


def run(rng_seed=0):
    df = answers()
    sub = analyze.item_level(df)
    res = analyze.analyze_subset(sub, "countdown", REPS, analyze.subset_rng(0), 0.03)
    rows = analyze.truncation_subset(df, "countdown", res, REPS, analyze.subset_rng(rng_seed), 0.03)
    return rows, res["did"]


def test_truncation_table_counts_rates_and_gap():
    rows, _ = run()
    t = {r["model"]: r for r in rows}
    e, c = t["countdown-rl-3b"], t["qwen2.5-3b-instruct"]
    assert (e["home_answers"], e["home_truncated"], e["away_truncated"]) == (40, 12, 0)
    assert e["home_rate"] == pytest.approx(0.30) and e["away_rate"] == 0
    assert (e["away_ci_low"], e["away_ci_high"]) == (0, pytest.approx(analyze.wilson(0, 40)[1]))
    assert e["trunc_gap"] == pytest.approx(0.30) and e["trunc_gap_ci_low"] > 0
    assert c["trunc_gap"] == pytest.approx(0.0)


def test_did_columns_are_exact_and_match_truncation_py():
    _, did_rows = run()
    (d,) = did_rows
    assert d["did"] == pytest.approx(-0.10)
    assert d["trunc_gap_diff"] == pytest.approx(0.30) and d["truncation_sensitive"]
    assert d["did_completed"] == pytest.approx(8 / 14 - 0.5)
    assert d["did_completed_ci95_low"] <= d["did_completed"] <= d["did_completed_ci95_high"]
    assert np.isnan(d["r_significance_lost"]) or d["verdict"] in ("positive", "negative")
    # the same point values from EVAL-9's implementation
    (ref,) = T.treatments(T.prepare(answers().assign(item_file="x")), "countdown", 50, np.random.default_rng(0),
                          0.03, [])[1]
    assert d["did_completed"] == pytest.approx(ref["c"])
    assert d["trunc_gap_diff"] == pytest.approx(ref["trunc_gap"])


def test_checks_must_reuse_the_main_draws():
    with pytest.raises(RuntimeError, match="item draws"):
        run(rng_seed=1)


def test_old_did_columns_are_untouched():
    df = answers()
    sub = analyze.item_level(df)
    before = analyze.analyze_subset(sub, "countdown", REPS, analyze.subset_rng(0), 0.03)["did"]
    _, after = run()
    assert [{k: r[k] for k in before[0]} for r in after] == before
    assert list(after[0])[: len(before[0])] == list(before[0])  # the new columns come after the old ones


@pytest.mark.parametrize("did, slope, expected", [(-0.2, 0.4, 0.5), (-0.2, 0.1, float("inf")), (0.0, 0.3, 0.0),
                                                  (0.3, -0.6, 0.5)])
def test_r_significance_lost(did, slope, expected):
    assert analyze.r_significance_lost(np.full(100, did), np.full(100, slope)) == expected


def test_wilson_matches_truncation_py():
    for k, n in ((0, 100), (23, 100), (5, 7)):
        assert analyze.wilson(k, n) == pytest.approx(T.wilson(k, n))
    assert np.isnan(analyze.wilson(0, 0)).all()


def test_r_uses_unknown_answers_not_all_truncated_ones():
    # the exposed model's home truncations are all already correct: nothing is unknown, so no rate r can move the
    # DiD (r lost = inf), although its truncation gap is +50 points
    rows = []
    for model, side, correct, cut in (("countdown-rl-3b", "home", 10, 10), ("countdown-rl-3b", "away", 18, 0),
                                      ("qwen2.5-3b-instruct", "home", 10, 0), ("qwen2.5-3b-instruct", "away", 10, 0)):
        gen = "tinyzero" if side == "home" else "reasoning_gym"
        for size in (3, 4):
            for i in range(N):
                rows.append({"model": model, "task": "countdown", "generator": gen, "home_away": side,
                             "region": "in_range", "size": size, "level": 0, "prompt_version": "native",
                             "role": "exposed" if model == "countdown-rl-3b" else "parent",
                             "item_id": f"{gen}-{size}-{i}", "sample": 0, "correct": int(i < correct),
                             "parse_status": "truncated" if i < cut else "ok"})
    df = pd.DataFrame(rows)
    res = analyze.analyze_subset(analyze.item_level(df), "countdown", REPS, analyze.subset_rng(0), 0.03)
    analyze.truncation_subset(df, "countdown", res, REPS, analyze.subset_rng(0), 0.03)
    (d,) = res["did"]
    assert d["verdict"] == "negative" and d["trunc_gap_diff"] == pytest.approx(0.5)
    assert d["r_significance_lost"] == float("inf")
