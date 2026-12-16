"""GEN-8 R1: repro_synlogic.py (SynLogic-Easy validation under SynLogic's own verifiers) and the responses sub-folder
in run_vllm.py, modal_app.py and plan_runs.py. No vLLM, no Modal, no network; needs the SynLogic clone and
requirements-repro.txt."""

import ast
import json
import sys
import types

import pandas as pd
import pytest

import config
import items
import repro_synlogic as R
import run_vllm
import solve
from tools import audit_synlogic_futoshiki as audit


@pytest.fixture(scope="module")
def val_rows():
    return items.read_jsonl(R.VAL_FILE)


def reward_example_functions():
    """_extract_solution_with_thought from SynLogic's docs/reward_example.py, executed from its source (importing the
    file would load every verifier and pydantic)."""
    src = (config.SYNLOGIC_DIR / "docs" / "reward_example.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("_extract")
            or isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "").startswith("THOUGHT")]
    ns = {"re": __import__("re")}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "reward_example", "exec"), ns)  # noqa: S102
    return ns["_extract_solution_with_thought"]


# ---------------------------------------------------------------- the data file


def test_val_file(val_rows):
    assert len(val_rows) == 270 and len({r["id"] for r in val_rows}) == 270
    counts = pd.Series([r["data_source"] for r in val_rows]).value_counts()
    assert len(counts) == 27 and set(counts) == {10}
    for r in val_rows:
        assert r["task"] == "synlogic_val" and r["wrapper_version"] == "synlogic-val"
        assert r["prompt_native"].startswith("Solve the following problem step by step.")
        assert r["source"]["revision"] == R.REVISION
        json.loads(r["game_data"])
    assert R.VAL_FILE.parent.name == "repro" and R.VAL_FILE.parent != config.ITEMS_DIR


def test_convert_keeps_the_user_message(tmp_path):
    game = {"question": "q", "answer": "a", "metadata": {}}
    df = pd.DataFrame({
        "data_source": ["val/futoshiki"],
        "prompt": [[{"role": "user", "content": "Solve ... exactly"}]],
        "extra_info": [{"game_data_str": json.dumps(game)}],
    })
    df.to_parquet(tmp_path / "v.parquet")
    rows = R.convert(tmp_path / "v.parquet", tmp_path / "out.jsonl")
    assert rows[0]["id"] == "synlogic-val-000-futoshiki" and rows[0]["prompt_native"] == "Solve ... exactly"
    assert items.read_jsonl(tmp_path / "out.jsonl") == rows
    bad = df.assign(prompt=[[{"role": "system", "content": "x"}, {"role": "user", "content": "y"}]])
    bad.to_parquet(tmp_path / "bad.parquet")
    with pytest.raises(ValueError, match="one user message"):
        R.convert(tmp_path / "bad.parquet", tmp_path / "bad.jsonl")


# ---------------------------------------------------------------- SynLogic's reward rule


@pytest.mark.parametrize("response", [
    "<think>abc</think><answer>[[1 2,2 1]]</answer>",
    "<think>a</think> x <answer> 42 </answer> tail",
    "no think tags <answer>7</answer>",
    "<think>a</think>no answer tags",
    "<think>a</think><answer>1</answer></think><answer>2</answer>",
    "plain text",
])
def test_extraction_matches_reward_example(response):
    assert R.extract_answer(response) == reward_example_functions()(response)


@pytest.mark.parametrize("response, ok", [
    ("<think>x</think><answer>y</answer>", True),
    ("<think>x</think>\n<answer>y</answer>", True),
    ("Sure. <think>x</think><answer>y</answer>", False),  # must start with <think>
    ("<think>x</think><answer>y</answer>\n", False),  # must end with </answer>
    ("<think>x<think>y</think><answer>z</answer>", False),  # one of each tag
    ("<think>x</think><answer>y</answer><answer>z</answer>", False),
])
def test_format_rule(response, ok):
    assert R.format_ok(response) is ok


def test_every_task_has_a_verifier(val_rows):
    classes = R.verifier_classes(r["data_source"] for r in val_rows)
    assert len(classes) == 27


def test_judge_on_futoshiki(val_rows):
    classes = R.verifier_classes(["futoshiki"])
    for r in val_rows:
        if r["data_source"] != "futoshiki":
            continue
        game = json.loads(r["game_data"])
        count, grid = solve.solve_futoshiki(audit.puzzle_from_game_data(game))
        if count == 0:
            continue
        answer = "[[" + ",".join(" ".join(map(str, row)) for row in grid) + "]]"
        v = classes["futoshiki"]()
        assert R.judge(v, r["game_data"], f"<think>work</think><answer>{answer}</answer>")[:3] == (True, True, True)
        assert R.judge(v, r["game_data"], f"Let me think. </think><answer>{answer}</answer>")[:3] == (False, True, False)
        assert R.judge(v, r["game_data"], "<think>work</think><answer>[[1 1 1 1]]</answer>")[:3] == (True, False, False)
        return
    pytest.fail("no solvable Futoshiki row")


# ---------------------------------------------------------------- scoring and the report


def test_avg_at_k():
    df = pd.DataFrame({"item_id": ["a"] * 4 + ["b"] * 4, "c": [1, 1, 0, 0, 1, 1, 1, 1]})
    est, lo, hi = R.avg_at_k(df, "c")
    assert est == pytest.approx(75.0) and lo <= est <= hi


def test_verdicts():
    assert R.verdict("synlogic-7b-16k", (44.0, 39.0, 49.0), (50.0, 45.0, 55.0)).startswith("REPRODUCED")
    assert R.verdict("synlogic-7b-16k", (30.0, 25.0, 35.0), (50.0, 45.0, 55.0)).startswith(
        "NOT reproduced (gated and ungated bracket")
    assert R.verdict("synlogic-7b-16k", (51.0, 47.0, 55.0), (52.0, 48.0, 56.0)).startswith("NOT reproduced:")
    assert R.verdict("qwen2.5-7b-instruct-16k", (9.0, 5.0, 13.0), (9.0, 5.0, 13.0)).startswith("as reported")
    assert R.verdict("qwen2.5-7b-instruct-16k", (20.0, 15.0, 25.0), (20.0, 15.0, 25.0)).startswith("NOT as reported")
    assert R.verdict("synlogic-7b-16k", (44.0, 39.0, 49.0), (44.0, 39.0, 49.0), 269, 270).startswith("INCOMPLETE")
    assert R.verdict("synlogic-7b-16k", (44.0, 39.0, 49.0), (44.0, 39.0, 49.0), 270, 270).startswith("REPRODUCED")


def test_score_end_to_end(monkeypatch, tmp_path, val_rows):
    monkeypatch.setattr(config, "RESPONSES_DIR", tmp_path / "responses")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    fut = [r for r in val_rows if r["data_source"] == "futoshiki"]
    recs = []
    for r in fut:
        game = json.loads(r["game_data"])
        count, grid = solve.solve_futoshiki(audit.puzzle_from_game_data(game))
        text = ("<think>w</think><answer>[[" + ",".join(" ".join(map(str, g)) for g in grid) + "]]</answer>"
                if count else "<think>w</think><answer>[[1 2 3 4,1 2 3 4,1 2 3 4,1 2 3 4]]</answer>")
        for k in range(2):
            recs.append({"item_id": r["id"], "sample": k, "text": text, "finish_reason": "stop", "gen_tokens": 9})
    path = R.responses_dir("synlogic-7b-16k") / "synlogic_easy_val_native.jsonl"
    path.parent.mkdir(parents=True)
    items.write_jsonl(path, recs)
    df = R.score(["synlogic-7b-16k"])
    assert len(df) == 20 and df.correct_gated.sum() == 8  # the 4 solvable puzzles, 2 samples each
    summary = (tmp_path / "results" / "repro_synlogic" / "summary.md").read_text(encoding="utf-8")
    assert "| synlogic-7b-16k | 2-2 | 40.0" in summary
    assert "INCOMPLETE: 10 of 270 items" in summary and "REPRODUCED" not in summary  # no verdict on a subset
    per_task = pd.read_csv(tmp_path / "results" / "repro_synlogic" / "per_task.csv")
    assert per_task.loc[0, "task"] == "futoshiki" and per_task.loc[0, "gated"] == 40.0


# ---------------------------------------------------------------- the responses sub-folder in the run path


def test_check_responses_subdir():
    run_vllm.check_responses_subdir("repro_synlogic", ["repro/synlogic_easy_val.jsonl"])
    run_vllm.check_responses_subdir("", ["items/futoshiki_synlogic_eval_pilot.jsonl"])
    with pytest.raises(ValueError, match="takes only item files from repro/"):
        run_vllm.check_responses_subdir("repro_synlogic", ["items/futoshiki_synlogic_eval_pilot.jsonl"])
    with pytest.raises(ValueError, match="need --responses-subdir"):
        run_vllm.check_responses_subdir("", ["repro/synlogic_easy_val.jsonl"])
    with pytest.raises(ValueError, match="unknown responses subdir"):
        run_vllm.check_responses_subdir("elsewhere", ["repro/synlogic_easy_val.jsonl"])
    assert run_vllm.responses_folder("m", "repro_synlogic") == "repro_synlogic/m"
    assert run_vllm.responses_folder("m") == "m"


def test_run_writes_to_the_subfolder(monkeypatch, tmp_path):
    calls = {}
    mod = types.ModuleType("vllm")
    mod.__version__ = "0.0.fake"

    class SamplingParams:
        def __init__(self, **kw):
            self.kw = kw

    class Tok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": text.split()}

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return "<chat>" + messages[0]["content"] + "</chat>"

    class LLM:
        def __init__(self, **kw):
            calls["llm"] = kw

        def get_tokenizer(self):
            return Tok()

        def generate(self, texts, params):
            calls.setdefault("texts", []).extend(texts)
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text="<think>x</think><answer>1</answer>",
                                                                         finish_reason="stop", token_ids=[1])
                                                   for _ in range(p.kw["n"])]) for p in params]

    mod.LLM, mod.SamplingParams = LLM, SamplingParams
    monkeypatch.setitem(sys.modules, "vllm", mod)
    monkeypatch.setattr(config, "RESPONSES_DIR", tmp_path / "responses")
    monkeypatch.setattr(sys, "argv", ["run_vllm.py", "--model", "synlogic-7b-16k", "--items", str(R.VAL_FILE),
                                      "--prompt", "native", "--samples", "4", "--limit", "2",
                                      "--responses-subdir", "repro_synlogic"])
    run_vllm.main()
    first = items.read_jsonl(R.VAL_FILE)[0]
    assert calls["texts"][0] == "<chat>" + first["prompt_native"] + "</chat>"  # the dataset's message, verbatim
    out = tmp_path / "responses" / "repro_synlogic" / "synlogic-7b-16k"
    recs = items.read_jsonl(out / "synlogic_easy_val_native.jsonl")
    assert len(recs) == 8 and {r["wrapper_version"] for r in recs} == {"synlogic-val"}
    assert (out / "run_log.jsonl").is_file()
    assert not (tmp_path / "responses" / "synlogic-7b-16k").exists()  # nothing in the main folder


def test_run_refuses_repro_files_without_the_subfolder(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setattr(config, "RESPONSES_DIR", tmp_path / "responses")
    monkeypatch.setattr(sys, "argv", ["run_vllm.py", "--model", "synlogic-7b-16k", "--items", str(R.VAL_FILE),
                                      "--prompt", "native"])
    with pytest.raises(SystemExit, match="need --responses-subdir"):
        run_vllm.main()
    assert not (tmp_path / "responses").exists()
