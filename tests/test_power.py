"""EVAL-7: the closed-form power calculation in power.py agrees with the bootstrap that analyze.py runs."""

import json
import math

import pandas as pd
import pytest

import power

EXPOSED = ((0.40, 0.40), (0.25, 0.25))  # home advantage 15
PARENT = ((0.06, 0.02), (0.03, 0.00))  # the pilot's qwen2.5-7b, in-range cells: home advantage 2.5


def test_item_variance_limits():
    p = 0.3
    assert power.item_variance(p, 1, 0.5) == pytest.approx(p * (1 - p))
    assert power.item_variance(p, 4, 1.0) == pytest.approx(p * (1 - p))  # samples of an item all agree
    assert power.item_variance(p, 4, 0.0) == pytest.approx(p * (1 - p) / 4)  # samples independent


@pytest.mark.parametrize("rho", [0.0, 0.3, 0.6, 1.0])
@pytest.mark.parametrize("k", [2, 4, 8])
def test_for_a_fixed_number_of_answers_one_sample_per_puzzle_is_never_worse(rho, k):
    n = 100
    assert power.se_did(EXPOSED, PARENT, n * k, 1, rho) <= power.se_did(EXPOSED, PARENT, n, k, rho) + 1e-12


def test_puzzles_needed_scales_with_the_inverse_square_of_the_effect():
    n10 = power.puzzles_needed(0.10, EXPOSED, PARENT, 1, 1.0)
    n20 = power.puzzles_needed(0.20, EXPOSED, PARENT, 1, 1.0)
    assert n10 == pytest.approx(4 * n20, abs=4)
    se = power.se_did(EXPOSED, PARENT, n10, 1, 1.0)
    assert power.detectable(se) <= 0.10 < power.detectable(power.se_did(EXPOSED, PARENT, n10 - 1, 1, 1.0))


def test_formula_matches_the_bootstrap_and_gives_the_planned_power():
    # planted DiD 0.125; n from the formula for 80% power; the real bootstrap (analyze.py) on simulated data
    n = power.puzzles_needed(0.125, EXPOSED, PARENT, 2, 0.5, k_comparison=1)
    share, se_boot = power.simulate_power(EXPOSED, PARENT, n, 2, 0.5, sims=200, reps=300, seed=3, k_comparison=1)
    assert se_boot == pytest.approx(power.se_did(EXPOSED, PARENT, n, 2, 0.5, k_comparison=1), rel=0.06)
    assert 0.70 <= share <= 0.90


def test_no_effect_is_rarely_called_significant():
    null = ((0.40, 0.40), (0.375, 0.375))  # same home advantage as PARENT: DiD 0
    share, _ = power.simulate_power(null, PARENT, 200, 1, 1.0, sims=200, reps=300, seed=4)
    assert share <= 0.10


def test_equivalence_sample_size_gives_the_verdict_with_the_planned_power():
    # true DiD 0 near the floor, as measured for Futoshiki; both 90% bounds must fall inside +/-3 points
    null = ((0.06, 0.06), (0.035, 0.035))
    n = power.puzzles_for_equivalence(0.03, null, PARENT, 1, 1.0)
    se = power.se_did(null, PARENT, n, 1, 1.0)
    assert (power.Z90 + 1.281552) * se == pytest.approx(0.03, rel=0.01)  # 90% per side for 80% on both
    _, _, share = power.simulate_power(null, PARENT, n, 1, 1.0, sims=200, reps=300, seed=6, margin=0.03)
    assert 0.70 <= share <= 0.90


def test_an_impossible_did_gets_no_sample_size():
    t = power.scenario_table(PARENT, exposed_home=(0.10, 0.40), rhos=(1.0,), ks=(1,))
    low, high = t.iloc[0], t.iloc[1]
    assert pd.isna(low.n_did10) and pd.isna(low.n_did20)  # 10% home cannot drop 10 + 2.5 points
    assert high.n_did10 > high.n_did20 > 0


def test_measured_seconds_and_cost(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    logs = [
        {"item_file": "futoshiki_synlogic_eval_smoke.jsonl", "items": 5, "samples": 1, "seconds": 99.0},
        {"item_file": "futoshiki_synlogic_eval_pilot.jsonl", "items": 100, "samples": 1, "seconds": 200.0},
        {"item_file": "futoshiki_reasoning_gym_eval_pilot.jsonl", "items": 50, "samples": 2, "seconds": 100.0},
        {"item_file": "futoshiki_reasoning_gym_eval_pilot.jsonl", "items": 0, "samples": 1, "seconds": 0.0},
    ]
    (d / "run_log.jsonl").write_text("\n".join(json.dumps(r) for r in logs) + "\n", encoding="utf-8")
    sec = power.measured_seconds_per_answer(tmp_path)
    assert sec == {("m", "futoshiki"): pytest.approx(300.0 / 200)}
    cost = power.design_cost(10, 2, {"m": 3}, sec, "futoshiki")["m"]
    assert cost == pytest.approx(10 * 2 * 2 * 2 * 3 * 1.5 * power.GPU_DOLLARS_PER_HOUR / 3600)


def _planted_scores(n=20):
    """Two in-range cells, one prompt; exact accuracies per (model, generator)."""
    acc = {("synlogic-7b", "exposed"): (0.50, 0.30), ("qwen2.5-7b", "parent"): (0.20, 0.20),
           ("qwen2.5-7b-instruct", "broad"): (0.10, 0.05)}
    rows = []
    for (model, role), (home, away) in acc.items():
        for gen, a, side in (("synlogic", home, "home"), ("reasoning_gym", away, "away")):
            for level in (0, 1):
                for i in range(n):
                    rows.append({"model": model, "role": role, "task": "futoshiki", "generator": gen,
                                 "home_away": side, "region": "in_range", "size": 4, "level": level,
                                 "prompt_version": "native", "item_id": f"{gen}-{level}-{i}", "sample": 0,
                                 "correct": int(i < round(a * n)), "parse_status": "ok"})
    return pd.DataFrame(rows)


def test_measured_design_reads_the_pilot_cells():
    stats = power.cell_stats(_planted_scores())
    assert set(stats.n_items) == {20} and set(stats.samples) == {1}
    did = pd.DataFrame(columns=["task", "prompt_version", "versus", "ci95_low", "ci95_high"])
    rows = {r["versus"]: r for r in power.measured_design(stats, did, "futoshiki")}
    parent = rows["qwen2.5-7b"]
    assert parent["did_pilot"] == pytest.approx(0.20)
    assert parent["n_pilot"] == 20 and parent["se_bootstrap"] is None
    assert parent["mde_n50"] > parent["mde_n100"] > parent["mde_n300"]
    assert parent["n_did10"] > parent["n_did20"] > 0
    assert rows["qwen2.5-7b-instruct"]["did_pilot"] == pytest.approx(0.15)
    assert math.isfinite(parent["n_equiv"])


def test_zero_cell_bound_binds_below_99_puzzles_at_a_3_point_margin():
    assert power.zero_cell_bound(50) == pytest.approx(0.058, abs=0.001)  # the audit's 5.8%
    assert power.zero_cell_bound(98) > 0.03 >= power.zero_cell_bound(99)


# ---------------------------------------------------------------- review EVAL-7: feasibility by the equal-weight mean


@pytest.mark.parametrize("home, gap", [((0.40, 0.40), 0.15), ((0.64, 0.18), 0.21), ((0.64, 0.18), 0.41),
                                       ((0.06, 0.09), 0.02), ((0.20, 0.10), -0.05)])
def test_plant_away_gives_exactly_the_requested_home_advantage(home, gap):
    away = power.plant_away(home, gap)
    assert away is not None and min(away) >= 0 and max(away) <= 1
    assert sum(h - a for h, a in zip(home, away)) / len(home) == pytest.approx(gap, abs=1e-9)


def test_plant_away_spreads_the_shift_when_one_cell_cannot_carry_it():
    # countdown native, rl model: home 0.64 (3 numbers) and 0.18 (4 numbers); a gap of 0.21 is above 0.18
    away = power.plant_away((0.64, 0.18), 0.21)
    assert away[1] == 0.0 and away[0] == pytest.approx(0.64 - 0.24)


def test_a_gap_above_the_mean_home_accuracy_is_not_possible():
    assert power.plant_away((0.06, 0.09), 0.10) is None  # Futoshiki native pilot: 7.5% < 10 points
    assert power.plant_away((0.06, 0.09), 0.075) is not None


def _countdown_scores(n=20):
    """Exposed home 0.65 / 0.15 (mean 0.40), away 0.45 / 0.15; base at 0 except one home success per cell."""
    acc = {("countdown-rl-3b", "exposed"): ((0.65, 0.15), (0.45, 0.15)),
           ("qwen2.5-3b", "base"): ((0.05, 0.05), (0.0, 0.0))}
    rows = []
    for (model, role), (home, away) in acc.items():
        for gen, side, accs in (("tinyzero", "home", home), ("reasoning_gym", "away", away)):
            for size, a in zip((3, 4), accs):
                for i in range(n):
                    rows.append({"model": model, "role": role, "task": "countdown", "generator": gen,
                                 "home_away": side, "region": "in_range", "size": size, "level": 0,
                                 "prompt_version": "native", "item_id": f"{gen}-{size}-{i}", "sample": 0,
                                 "correct": int(i < round(a * n)), "parse_status": "ok"})
    return pd.DataFrame(rows)


def test_countdown_20_point_did_is_possible_by_the_mean_even_if_one_cell_is_below_20():
    stats = power.cell_stats(_countdown_scores())
    did = pd.DataFrame(columns=["task", "prompt_version", "versus", "ci95_low", "ci95_high"])
    (row,) = power.measured_design(stats, did, "countdown")
    assert row["needed_home_did20"] == pytest.approx(0.25)  # 20 points + the base's 5-point home advantage
    assert row["exposed_home"] == pytest.approx(0.40)  # above 0.25, although the 4-number cell is 0.15
    assert row["n_did20"] > 0
    assert row["exposed_home_ci_high"] == pytest.approx(power.wilson(16, 40)[1], abs=1e-3)
