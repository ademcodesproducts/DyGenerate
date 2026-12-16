"""EVAL-1: score.py and analyze.py end to end on fake responses with a planted, known effect.

Items are built here with items.make_item and the canonical forms (no files in items/ are needed).
Fake responses are written to tmp_path in the docs/CONTRACTS.md section 2 layout, never to
HARNESS_SHARED. Each model gets an exact accuracy per (generator, size) cell: the first round(p * N)
items of a cell are answered correctly, the rest fail in one of four ways (wrong answer, cut off,
malformed, no tags). Because the patterns are fixed, every cell accuracy, home advantage, difference
in differences and ranking swap below is known exactly before analyze.py runs.

test_real_smoke_items reruns the row-level checks on the committed smoke items once GEN-2 lands.
"""

import json
import random
import sys
from pathlib import Path

import pandas as pd
import pytest

import analyze
import config
import items
import score
import verify

N_PER_CELL = 20
REPS = 1000

# Planted accuracy per (model, prompt version, generator, size). Every level of a size gets the same
# value. Futoshiki: sizes 4 (inside range B) and 5 (beyond). Countdown: 3 and 4 inside, 5 beyond.
FUT_HOME, FUT_AWAY = "synlogic", "reasoning_gym"
CD_HOME, CD_AWAY = "tinyzero", "reasoning_gym"


def _cells(home4, home5, away4, away5):
    return {
        (FUT_HOME, 4): home4,
        (FUT_HOME, 5): home5,
        (FUT_AWAY, 4): away4,
        (FUT_AWAY, 5): away5,
    }


def _cd_cells(home_in, home_out, away_in, away_out):
    return {
        (CD_HOME, 3): home_in,
        (CD_HOME, 4): home_in,
        (CD_HOME, 5): home_out,
        (CD_AWAY, 3): away_in,
        (CD_AWAY, 4): away_in,
        (CD_AWAY, 5): away_out,
    }


PLAN = {
    # Native prompt: the exposed model has a 40-point home advantage, the parent and the broad model none.
    ("synlogic-7b", "native"): _cells(0.80, 0.30, 0.40, 0.20),
    ("qwen2.5-7b", "native"): _cells(0.50, 0.30, 0.50, 0.30),
    ("qwen2.5-7b-instruct", "native"): _cells(0.60, 0.45, 0.60, 0.45),
    # Canonical prompt: the exposed model answers exactly like its parent, so DiD is 0 in every rep.
    ("synlogic-7b", "canonical"): _cells(0.50, 0.30, 0.50, 0.30),
    ("qwen2.5-7b", "canonical"): _cells(0.50, 0.30, 0.50, 0.30),
    # Countdown, native prompt only: exposed home advantage 35 points, parent none.
    ("countdown-rl-3b", "native"): _cd_cells(0.70, 0.20, 0.35, 0.20),
    ("qwen2.5-3b-instruct", "native"): _cd_cells(0.30, 0.30, 0.30, 0.30),
}

# Share of a cell's items that a model gets right but answers only as \boxed{...} (status boxed_only):
# 0 in `correct`, 1 in `correct_lenient`. The broad model does this on 15% of away items, which gives it a
# spurious +15-point home advantage under `correct` that vanishes under `correct_lenient`.
BOXED_SHARE = {
    ("qwen2.5-7b-instruct", "native"): {(FUT_AWAY, 4): 0.15, (FUT_AWAY, 5): 0.15},
}

FAILURE_KINDS = ["wrong", "truncated", "malformed", "no_answer"]
EXPECTED_STATUS = {
    "correct": "ok",
    "correct_then_cut": "truncated",  # a complete answer block before the cut still counts
    "wrong": "ok",
    "truncated": "truncated",
    "malformed": "malformed",
    "no_answer": "no_answer",
    "boxed": "boxed_only",
}


def is_correct(kind, lenient=False):
    return int(kind.startswith("correct") or (lenient and kind == "boxed"))


# ---------------------------------------------------------------- items


def _latin_square(n, rng):
    rows = [[(r + c) % n + 1 for c in range(n)] for r in range(n)]
    rng.shuffle(rows)
    cols = list(range(n))
    rng.shuffle(cols)
    return [[row[c] for c in cols] for row in rows]


def _futoshiki_item(generator, size, level, seed):
    rng = random.Random(seed)
    grid = _latin_square(size, rng)
    cells = [(r, c) for r in range(size) for c in range(size)]
    givens = [[r, c, grid[r][c]] for r, c in rng.sample(cells, 2 + level)]
    lt = []
    for r, c in rng.sample(cells, 3 + 2 * level):
        r2, c2 = (r, c + 1) if c + 1 < size else (r + 1 if r + 1 < size else r - 1, c)
        a, b = ([r, c], [r2, c2]) if grid[r][c] < grid[r2][c2] else ([r2, c2], [r, c])
        lt.append([a, b])
    puzzle = items.canonical_futoshiki(size, givens, lt)
    return items.make_item(
        "futoshiki", generator, "test", size, level, {}, seed, "eval", puzzle, grid,
        "generator", "native text", None, n_solutions=2,
    )


def _countdown_item(generator, size, seed):
    rng = random.Random(seed)
    numbers = [rng.randint(1, 99) for _ in range(size)]
    puzzle = items.canonical_countdown(numbers, sum(numbers))
    answer = " + ".join(str(x) for x in numbers)
    return items.make_item(
        "countdown", generator, "test", size, 0, {}, seed, "eval", puzzle, answer,
        "generator", "native text", None,
    )


def build_items():
    """{item file name: [items]}, N_PER_CELL distinct items per (generator, size, level) cell."""
    files, seed = {}, 0
    for gen in (FUT_HOME, FUT_AWAY):
        recs = []
        for size in (4, 5):
            for level in (0, 1):
                ids = set()
                while len(ids) < N_PER_CELL:
                    seed += 1
                    it = _futoshiki_item(gen, size, level, seed)
                    if it["id"] not in ids:
                        ids.add(it["id"])
                        recs.append(it)
        files[f"futoshiki_{gen}_eval_smoke.jsonl"] = recs
    for gen in (CD_HOME, CD_AWAY):
        recs = []
        for size in (3, 4, 5):
            ids = set()
            while len(ids) < N_PER_CELL:
                seed += 1
                it = _countdown_item(gen, size, seed)
                if it["id"] not in ids:
                    ids.add(it["id"])
                    recs.append(it)
        files[f"countdown_{gen}_eval_smoke.jsonl"] = recs
    return files


# ---------------------------------------------------------------- fake responses


def _format_answer(item, k):
    """The reference answer in one of the formats the models use (rotated by k)."""
    ans = item["answer"]
    if item["task"] == "countdown":
        return [ans, f"{ans} = {item['puzzle']['target']}", f"$ {ans} $"][k % 3]
    rows = [" ".join(str(v) for v in row) for row in ans]
    return ["\n".join(rows), "[[" + ",".join(rows) + "]]", ", ".join(rows)][k % 3]


def _grid_text(grid):
    return "\n".join(" ".join(str(v) for v in row) for row in grid)


def _wrong_answer(item):
    """A well-formed answer that fails our checker, whatever the reference answer looks like."""
    ans = item["answer"]
    if item["task"] == "countdown":
        # an extra number breaks the use-every-number-once rule; doubling misses any target >= 1
        candidates = [(e, e) for e in (f"({ans}) + 1", f"({ans}) * 2")]
    else:
        n = len(ans)
        shifted = [ans[0]] + ans[:-1]  # rows 1 and 2 equal: every column repeats a number
        ones = [[1] * n for _ in range(n)]
        candidates = [(_grid_text(g), g) for g in (shifted, ones)]
    for text, parsed in candidates:
        if verify.check_item(item, parsed) == 0:
            return text
    raise AssertionError(f"no wrong answer found for {item['id']}")


def response_text(item, kind, k):
    think = "<think>Let me work through the constraints step by step.</think>\n"
    if kind == "correct":
        return f"{think}<answer>{_format_answer(item, k)}</answer>", "stop"
    if kind == "correct_then_cut":
        return f"{think}<answer>{_format_answer(item, k)}</answer>\nLet me double-check", "length"
    if kind == "wrong":
        return f"{think}<answer>{_wrong_answer(item)}</answer>", "stop"
    if kind == "truncated":
        return "<think>Let me try the first row. If the top-left cell is", "length"
    if kind == "malformed":
        return f"{think}<answer>I could not find a solution.</answer>", "stop"
    if kind == "boxed":
        return f"{think}So the solution is $\\boxed{{{_format_answer(item, k)}}}$.", "stop"
    if kind == "no_answer":
        return f"{think}The answer is in my reasoning above.", "stop"
    raise ValueError(kind)


def outcome_kinds(n, p, boxed=0.0):
    """Fixed outcome for each of a cell's n items: round(p*n) right (the last round(boxed*n) of them only
    as \\boxed{}), then the four failure kinds."""
    n_correct, n_boxed = round(p * n), round(boxed * n)
    kinds = ["correct_then_cut" if i == 1 else "correct" for i in range(n_correct - n_boxed)]
    kinds += ["boxed"] * n_boxed
    kinds += [FAILURE_KINDS[i % len(FAILURE_KINDS)] for i in range(n - n_correct)]
    return kinds


def write_responses(responses_dir, item_files, plan):
    """Writes the CONTRACTS.md section 2 layout. Returns the expected rows: {(model, version, item_id): kind}."""
    expected = {}
    for (model, version), cells in plan.items():
        task = config.MODELS[model]["task"]
        for fname, recs in item_files.items():
            if not fname.startswith(task):
                continue
            out = []
            by_cell = {}
            for it in recs:
                by_cell.setdefault((it["params"]["size"], it["params"]["level"]), []).append(it)
            for (size, _level), cell_items in by_cell.items():
                key = (cell_items[0]["generator"], size)
                b = BOXED_SHARE.get((model, version), {}).get(key, 0.0)
                kinds = outcome_kinds(len(cell_items), cells[key], b)
                for k, (it, kind) in enumerate(zip(cell_items, kinds)):
                    text, finish = response_text(it, kind, k)
                    expected[(model, version, it["id"])] = kind
                    out.append(
                        {
                            "item_id": it["id"],
                            "model": model,
                            "hf_id": config.MODELS[model]["hf_id"],
                            "revision": config.MODELS[model].get("revision"),
                            "prompt_version": version,
                            "wrapper_version": 1,
                            "item_file": fname,
                            "sample": 0,
                            "text": text,
                            "finish_reason": finish,
                            "gen_tokens": len(text) // 4,
                            "max_new_tokens": config.MODELS[model]["max_new_tokens"],
                            "vllm": "test",
                        }
                    )
            stem = Path(fname).stem
            items.write_jsonl(Path(responses_dir) / model / f"{stem}_{version}.jsonl", out)
    return expected


def _planted_cell_acc(model, version, generator, size, lenient=False):
    # recomputed from outcome_kinds, so rounding of p * N is accounted for
    p = PLAN[(model, version)][(generator, size)]
    b = BOXED_SHARE.get((model, version), {}).get((generator, size), 0.0)
    kinds = outcome_kinds(N_PER_CELL, p, b)
    return sum(is_correct(k, lenient) for k in kinds) / N_PER_CELL


def planted_home_advantage(model, version, lenient=False):
    task = config.MODELS[model]["task"]
    spec = config.TASKS[task]
    diffs = [
        _planted_cell_acc(model, version, spec["home"], s, lenient)
        - _planted_cell_acc(model, version, g, s, lenient)
        for s, _ in sorted(spec["range_b"])
        for g in spec["generators"]
        if g != spec["home"]
    ]
    return sum(diffs) / len(diffs)


# ---------------------------------------------------------------- the pipeline


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    root = tmp_path_factory.mktemp("pipeline")
    items_dir, responses_dir, results_dir = root / "items", root / "responses", root / "results"
    item_files = build_items()
    for fname, recs in item_files.items():
        items.write_jsonl(items_dir / fname, recs)
    expected = write_responses(responses_dir, item_files, PLAN)
    # Two things score.py must skip: a run log, and a response whose item is not in items/.
    items.write_jsonl(responses_dir / "synlogic-7b" / "run_log.jsonl", [{"time": "x"}])
    stray = {
        "item_id": "futoshiki-synlogic-0000000000000000", "model": "synlogic-7b",
        "prompt_version": "native", "sample": 0, "text": "", "finish_reason": "stop",
        "gen_tokens": 0,
    }
    items.write_jsonl(responses_dir / "synlogic-7b" / "stray_native.jsonl", [stray])

    scores_csv = results_dir / "scores.csv"
    argv = sys.argv
    try:
        sys.argv = ["score.py", "--items-dir", str(items_dir), "--responses-dir",
                    str(responses_dir), "--out", str(scores_csv)]
        score.main()
        sys.argv = ["analyze.py", "--scores", str(scores_csv), "--out-dir", str(results_dir),
                    "--reps", str(REPS), "--seed", "0"]
        analyze.main()
    finally:
        sys.argv = argv
    return {"results": results_dir, "expected": expected, "items": item_files}


def test_every_row_is_marked_as_planted(pipeline):
    df = pd.read_csv(pipeline["results"] / "scores.csv")
    expected = pipeline["expected"]
    assert len(df) == len(expected)  # the run log and the stray response are not scored
    for row in df.itertuples():
        kind = expected[(row.model, row.prompt_version, row.item_id)]
        assert row.parse_status == EXPECTED_STATUS[kind], (row.model, row.item_id, kind)
        assert row.correct == is_correct(kind), (row.model, row.item_id, kind)
        assert row.correct_lenient == is_correct(kind, True), (row.model, row.item_id, kind)


def test_scores_csv_matches_contract(pipeline):
    df = pd.read_csv(pipeline["results"] / "scores.csv")
    assert list(df.columns) == [
        "model", "role", "task", "generator", "home_away", "region", "size", "level",
        "prompt_version", "wrapper_version", "item_file", "item_id", "sample", "correct",
        "correct_lenient", "parse_status", "gen_tokens", "n_solutions",
    ]
    assert set(df["parse_status"]) == {"ok", "truncated", "no_answer", "malformed", "boxed_only"}
    home = df["task"].map(lambda t: config.TASKS[t]["home"])
    assert ((df["home_away"] == "home") == (df["generator"] == home)).all()
    in_b = [(t, s, l) for t, s, l in zip(df["task"], df["size"], df["level"])]
    assert list(df["region"]) == [items.region(*k) for k in in_b]


def test_cell_accuracy_is_recovered(pipeline):
    cells = pd.read_csv(pipeline["results"] / "accuracy_by_cell.csv")
    assert len(cells) == sum(
        len(c) * (2 if config.MODELS[m]["task"] == "futoshiki" else 1)
        for (m, _), c in PLAN.items()
    )
    for r in cells.itertuples():
        assert r.n_items == N_PER_CELL
        assert r.acc == pytest.approx(
            _planted_cell_acc(r.model, r.prompt_version, r.generator, r.size)
        )


def test_home_advantage_is_recovered(pipeline):
    ha = pd.read_csv(pipeline["results"] / "home_advantage.csv")
    assert len(ha) == len(PLAN)
    for r in ha.itertuples():
        planted = planted_home_advantage(r.model, r.prompt_version)
        assert r.home_advantage == pytest.approx(planted)
        assert r.ci_low <= planted <= r.ci_high
        if planted >= 0.3:
            assert r.ci_low > 0, f"{r.model}: interval should exclude zero"


def test_did_is_recovered(pipeline):
    did = pd.read_csv(pipeline["results"] / "did.csv")
    got = {(r.task, r.prompt_version, r.exposed, r.versus): r for r in did.itertuples()}
    assert set(got) == {
        ("futoshiki", "native", "synlogic-7b", "qwen2.5-7b"),
        ("futoshiki", "native", "synlogic-7b", "qwen2.5-7b-instruct"),
        ("futoshiki", "canonical", "synlogic-7b", "qwen2.5-7b"),
        ("countdown", "native", "countdown-rl-3b", "qwen2.5-3b-instruct"),
    }
    for (task, version, exposed, versus), r in got.items():
        planted = planted_home_advantage(exposed, version) - planted_home_advantage(versus, version)
        assert r.did == pytest.approx(planted)
        assert r.ci95_low <= planted <= r.ci95_high
    assert got[("futoshiki", "native", "synlogic-7b", "qwen2.5-7b")].verdict == "positive"
    assert got[("futoshiki", "native", "synlogic-7b", "qwen2.5-7b-instruct")].verdict == "positive"
    assert got[("countdown", "native", "countdown-rl-3b", "qwen2.5-3b-instruct")].verdict == "positive"
    # identical answer patterns: every bootstrap rep gives exactly 0
    assert got[("futoshiki", "canonical", "synlogic-7b", "qwen2.5-7b")].verdict.startswith(
        "equivalent to zero"
    )


def test_item_sets_and_ranking_swaps(pipeline):
    sets = pd.read_csv(pipeline["results"] / "item_sets.csv")
    fut = sets[(sets["task"] == "futoshiki") & (sets["prompt_version"] == "native")]
    acc = {(r.model, r.set): r.acc for r in fut.itertuples()}

    def planted(model, cells):
        return sum(_planted_cell_acc(model, "native", g, s) for g, s in cells) / len(cells)

    # every cell weighs the same: G1 = 2 home cells in B, G2 = 2 home cells beyond, G4 = 4 away cells
    g1, g2 = [(FUT_HOME, 4)] * 2, [(FUT_HOME, 5)] * 2
    g4 = [(FUT_AWAY, 4)] * 2 + [(FUT_AWAY, 5)] * 2
    for model in ("synlogic-7b", "qwen2.5-7b", "qwen2.5-7b-instruct"):
        assert acc[(model, "G1")] == pytest.approx(planted(model, g1))
        assert acc[(model, "G2")] == pytest.approx(planted(model, g2))
        assert acc[(model, "G4")] == pytest.approx(planted(model, g4))
        assert acc[(model, "gold")] == pytest.approx(planted(model, g2 + g4))

    flips = pd.read_csv(pipeline["results"] / "ranking_flips.csv")
    fut = flips[(flips["task"] == "futoshiki") & (flips["prompt_version"] == "native")]
    swapped = {frozenset((r.model_a, r.model_b)) for r in fut.itertuples() if r.swapped}
    # the exposed model leads on G1 and trails on gold against both others; parent vs broad keeps its order
    assert swapped == {
        frozenset(("synlogic-7b", "qwen2.5-7b")),
        frozenset(("synlogic-7b", "qwen2.5-7b-instruct")),
    }
    # Countdown: exposed G1 0.70 vs parent 0.30, gold 0.275 vs 0.30, so the pair swaps
    cd = flips[flips["task"] == "countdown"]
    assert len(cd) == 1 and bool(cd["swapped"].iloc[0])


def test_lenient_sensitivity(pipeline):
    sens = pd.read_csv(pipeline["results"] / "sensitivity.csv")
    assert len(sens) == len(PLAN)
    got = {(r.task, r.prompt_version, r.model): r for r in sens.itertuples()}
    for (model, version), _ in PLAN.items():
        r = got[(config.MODELS[model]["task"], version, model)]
        assert r.home_advantage == pytest.approx(planted_home_advantage(model, version))
        assert r.home_advantage_lenient == pytest.approx(
            planted_home_advantage(model, version, lenient=True)
        )
    broad = got[("futoshiki", "native", "qwen2.5-7b-instruct")]
    assert broad.boxed_only_rate == pytest.approx(12 / 160)  # 3 of 20 items in each of 4 away cells
    assert broad.home_advantage == pytest.approx(0.15)  # format alone makes it look home-advantaged
    assert broad.home_advantage_lenient == pytest.approx(0.0)
    assert broad.did == pytest.approx(0.25)
    assert broad.did_lenient == pytest.approx(0.40)
    assert broad.did_lenient_verdict == "positive"
    exposed = got[("futoshiki", "native", "synlogic-7b")]
    assert exposed.boxed_only_rate == 0 and pd.isna(exposed.did_lenient)
    main_did = pd.read_csv(pipeline["results"] / "did.csv")  # the main table still uses `correct`
    row = main_did[(main_did["versus"] == "qwen2.5-7b-instruct")].iloc[0]
    assert row["did"] == pytest.approx(0.25)


def test_strict_and_lenient_intervals_share_bootstrap_draws(pipeline):
    # review BATCH-1: with no boxed answers the two scores are identical, so their intervals must be too
    ha = pd.read_csv(pipeline["results"] / "home_advantage.csv")
    did = pd.read_csv(pipeline["results"] / "did.csv")
    sens = pd.read_csv(pipeline["results"] / "sensitivity.csv")
    for r in sens[sens["boxed_only_rate"] == 0].itertuples():
        main = ha[(ha["task"] == r.task) & (ha["prompt_version"] == r.prompt_version) & (ha["model"] == r.model)]
        assert (main["ci_low"].item(), main["ci_high"].item()) == pytest.approx(
            (r.ha_lenient_ci_low, r.ha_lenient_ci_high)
        ), (r.task, r.prompt_version, r.model)
    # and the main DiD intervals match a lenient rerun wherever neither model boxed anything
    did_l = pd.read_csv(pipeline["results"] / "sensitivity_did.csv")
    merged = did.merge(did_l, on=["task", "prompt_version", "exposed", "versus"], suffixes=("", "_lenient"))
    assert len(merged) == len(did)
    boxed = sens.set_index(["task", "prompt_version", "model"])["boxed_only_rate"]
    for r in merged.itertuples():
        if boxed[(r.task, r.prompt_version, r.exposed)] == 0 and boxed[(r.task, r.prompt_version, r.versus)] == 0:
            assert (r.ci95_low, r.ci95_high) == pytest.approx((r.ci95_low_lenient, r.ci95_high_lenient))


def test_summary_and_plots_are_written(pipeline):
    res = pipeline["results"]
    summary = (res / "exp1_summary.md").read_text(encoding="utf-8")
    assert "## futoshiki, native prompt" in summary
    assert "## countdown, native prompt" in summary
    assert "synlogic-7b vs qwen2.5-7b (parent): +40.0" in summary
    assert "## Sensitivity: answers given only as \\boxed{} also count" in summary
    assert "qwen2.5-7b-instruct (broad): boxed_only 7.5%, home advantage +15.0 -> +0.0" in summary
    for name in ("plot_futoshiki_native.png", "plot_futoshiki_canonical.png",
                 "plot_countdown_native.png", "parse_status.csv", "sensitivity.csv"):
        assert (res / name).stat().st_size > 0, name


def test_truncation_table_and_did_columns(pipeline):
    # EVAL-10: counts from scores.csv, the gap from planted rows; correct_then_cut answers are truncated but correct
    res = pipeline["results"]
    df = pd.read_csv(res / "scores.csv")
    t = pd.read_csv(res / "truncation.csv")
    inr = df[df["region"] == "in_range"]
    for r in t.itertuples():
        g = inr[(inr["task"] == r.task) & (inr["prompt_version"] == r.prompt_version) & (inr["model"] == r.model)]
        for side in ("home", "away"):
            s = g[g["home_away"] == side]
            assert getattr(r, f"{side}_answers") == len(s)
            assert getattr(r, f"{side}_truncated") == (s["parse_status"] == "truncated").sum()
    did = pd.read_csv(res / "did.csv")
    added = ["trunc_gap_diff", "trunc_gap_diff_ci_low", "trunc_gap_diff_ci_high", "differential_truncation",
             "did_completed", "did_completed_ci95_low", "did_completed_ci95_high", "did_completed_verdict",
             "r_significance_lost", "rescue_rate_used", "truncation_robust"]
    assert list(did.columns[-len(added):]) == added
    assert list(pd.read_csv(res / "sensitivity_did.csv").columns) == list(did.columns[:-len(added)])
    # r is reported only for significant DiDs
    sig = did["verdict"].isin(["positive", "negative"])
    assert did.loc[~sig, "r_significance_lost"].isna().all() and did.loc[sig, "r_significance_lost"].notna().all()
    summary = (res / "exp1_summary.md").read_text(encoding="utf-8")
    assert "## Truncation" in summary and "count as wrong: the primary rule" in summary
    assert "Pilot evidence (Countdown, 4k diagnostic" in summary
    robust = pd.read_csv(res / "did.csv", keep_default_na=False)["truncation_robust"]  # "n/a" is a value
    assert set(robust[~sig]) <= {"n/a"} and set(robust[sig]) <= {"yes", "no"}


@pytest.mark.parametrize(
    "point, ci95, ci90, expected",
    [
        (0.10, (0.02, 0.18), (0.03, 0.17), "positive"),
        (-0.10, (-0.18, -0.02), (-0.17, -0.03), "negative"),
        (0.00, (-0.04, 0.04), (-0.02, 0.02), "equivalent to zero (within +/-3 pts)"),
        (0.00, (-0.06, 0.06), (-0.05, 0.05), "inconclusive"),
    ],
)
def test_verdict(point, ci95, ci90, expected):
    assert analyze.verdict(point, ci95, ci90, 0.03) == expected


# ---------------------------------------------------------------- rerun on real smoke items (after GEN-2)


def _real_smoke_files():
    return {p.name: items.read_jsonl(p) for p in sorted(config.ITEMS_DIR.glob("*_eval_smoke.jsonl"))}


def test_real_smoke_items(tmp_path):
    """Every committed smoke item, answered once per outcome kind (one sample each), is marked as expected."""
    files = _real_smoke_files()
    if not files:
        pytest.skip("no items/*_eval_smoke.jsonl in this checkout yet (they arrive with GEN-2)")
    kinds = list(EXPECTED_STATUS)
    expected = {}
    for fname, recs in files.items():
        items.write_jsonl(tmp_path / "items" / fname, recs)
        task = recs[0]["task"]
        model = next(m for m, s in config.MODELS.items() if s["task"] == task and s["role"] == "exposed")
        out = []
        for k, it in enumerate(recs):
            for sample, kind in enumerate(kinds):
                text, finish = response_text(it, kind, k)
                expected[(it["id"], sample)] = kind
                out.append({"item_id": it["id"], "model": model, "prompt_version": "native",
                            "item_file": fname, "sample": sample, "text": text,
                            "finish_reason": finish, "gen_tokens": 0})
        items.write_jsonl(tmp_path / "responses" / model / f"{Path(fname).stem}_native.jsonl", out)
    by_id, _ = score.load_items(tmp_path / "items")
    df, missing = score.score_rows(tmp_path / "responses", by_id)
    assert not missing
    assert len(df) == len(expected)
    for row in df.itertuples():
        kind = expected[(row.item_id, row.sample)]
        assert row.parse_status == EXPECTED_STATUS[kind], (row.item_file, row.item_id, kind)
        assert row.correct == is_correct(kind), (row.item_file, row.item_id, kind)
        assert row.correct_lenient == is_correct(kind, True), (row.item_file, row.item_id, kind)
