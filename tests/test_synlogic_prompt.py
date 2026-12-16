"""GEN-8 R2: the "synlogic" prompt version (SynLogic's own prompt format for every Futoshiki model).

No vLLM, no Modal, no network. The template is compared with SynLogic's own module in the clone (config.SYNLOGIC_DIR),
and the rendering with the questions SynLogic's generator wrote for our SynLogic items.
"""

import importlib.util
import re
import sys
import types

import pytest

import config
import items
import parse
import prompts
import run_vllm
import verify

FUT_SYN = config.ROOT / "items" / "futoshiki_synlogic_eval_pilot.jsonl"
FUT_RG = config.ROOT / "items" / "futoshiki_reasoning_gym_eval_pilot.jsonl"
CD = config.ROOT / "items" / "countdown_tinyzero_eval_smoke.jsonl"
CONSTRAINT = re.compile(r"^\((\d+),(\d+)\) ([<>]) \((\d+),(\d+)\)$")


def synlogic_prompt_module():
    path = config.SYNLOGIC_DIR / "games" / "tasks" / "futoshiki" / "scripts" / "futoshiki_prompt.py"
    spec = importlib.util.spec_from_file_location("synlogic_futoshiki_prompt", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_template_is_synlogics_own():
    assert prompts.SYNLOGIC_FUTOSHIKI_TEMPLATE == synlogic_prompt_module().ENGLISH_PROMPTS[0]


def split_question(text):
    """(lines other than constraints, set of constraint lines)."""
    lines = text.split("\n")
    return [ln for ln in lines if not CONSTRAINT.match(ln)], {ln for ln in lines if CONSTRAINT.match(ln)}


def test_rendering_matches_synlogics_generator_on_its_own_puzzles():
    """For our SynLogic items whose generator used the same template, our question equals SynLogic's, up to the order
    of the constraint lines (SynLogic's is random)."""
    same_template = 0
    for it in items.read_jsonl(FUT_SYN):
        native = it["native"]["question"]
        ours = prompts.synlogic_futoshiki_text(it["puzzle"])
        if "Game rules:" not in native:
            assert split_question(ours)[1] == split_question(native)[1]  # the constraints still match
            continue
        same_template += 1
        assert split_question(ours) == split_question(native), it["id"]
    assert same_template > 100  # about half of 400


@pytest.mark.parametrize("path", [FUT_SYN, FUT_RG])
def test_constraints_mean_what_the_puzzle_says(path):
    """Read the rendered text back as SynLogic's verifier would, and check every item's reference grid against it."""
    for it in items.read_jsonl(path):
        text = prompts.synlogic_futoshiki_text(it["puzzle"])
        n = it["puzzle"]["n"]
        grid_lines = text.split("Current puzzle:\n")[1].split("\n\n")[0].split("\n")
        assert len(grid_lines) == n
        givens = [(r, c, int(v)) for r, line in enumerate(grid_lines) for c, v in enumerate(line.split()) if v != "X"]
        assert sorted(givens) == sorted(tuple(g) for g in it["puzzle"]["givens"])
        lt = []
        section = text.split("Inequality constraints:\n")[1].split("\n\n")[0]
        if not it["puzzle"]["lt"]:
            assert section == "(none)"
            continue
        for line in section.split("\n"):
            r1, c1, sign, r2, c2 = CONSTRAINT.match(line).groups()
            a, b = (int(r1) - 1, int(c1) - 1), (int(r2) - 1, int(c2) - 1)
            assert a < b and abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1  # upper or left cell first, neighbours
            lt.append((a, b) if sign == "<" else (b, a))
        assert sorted(lt) == sorted((tuple(a), tuple(b)) for a, b in it["puzzle"]["lt"])
        assert verify.check_futoshiki({"n": n, "givens": givens, "lt": lt}, it["answer"]) == 1


def test_same_rendering_for_both_generators():
    syn, rg = items.read_jsonl(FUT_SYN)[0], items.read_jsonl(FUT_RG)[0]
    a, b = prompts.synlogic_prompt(syn), prompts.synlogic_prompt(rg)
    assert a.startswith(prompts.SYNLOGIC_HEADER + "\n\nThis is a 4x4 Futoshiki puzzle. Game rules:\n")
    assert b.startswith(prompts.SYNLOGIC_HEADER + "\n\nThis is a 4x4 Futoshiki puzzle. Game rules:\n")
    # only the grid and the constraint lines differ
    strip = lambda t: re.sub(r"Current puzzle:\n.*?\n\nInequality constraints:\n.*?\n\n", "", t, flags=re.S)  # noqa: E731
    assert strip(a) == strip(b)


def test_refused_for_countdown():
    with pytest.raises(ValueError, match="only for Futoshiki"):
        prompts.synlogic_prompt(items.read_jsonl(CD)[0])
    for model, cfg in config.MODELS.items():
        if cfg["task"] == "futoshiki":
            run_vllm.check_prompt_versions(model, cfg, ["native", "synlogic"])
        else:
            with pytest.raises(ValueError, match="only for futoshiki models"):
                run_vllm.check_prompt_versions(model, cfg, ["synlogic"])


def test_never_a_default_and_16k_variants():
    assert run_vllm.default_prompt_versions() == ["native", "canonical"]
    for name in ("synlogic-7b", "qwen2.5-7b-instruct", "qwen2.5-7b"):
        v = config.MODELS[f"{name}-16k"]
        assert v["max_new_tokens"] == 16384 and v["max_model_len"] == 18432
        assert {k: x for k, x in v.items() if k not in ("max_new_tokens", "max_model_len", "diagnostic")} == {
            k: x for k, x in config.MODELS[name].items() if k not in ("max_new_tokens", "max_model_len")}
        run_vllm.model_config(f"{name}-16k", "modal_l40s")  # fits the L40S profile


# ---------------------------------------------------------------- parse.py on SynLogic's trained answer format


@pytest.mark.parametrize("text", [
    "<think>\nRow 1 has a 4 at the end, so ... the grid is complete.\n</think>\n"
    "<answer>[[1 2 3 4,3 4 1 2,2 1 4 3,4 3 2 1]]</answer>",
    "<think>Draft: [[4 3 2 1,1 2 3 4,2 1 4 3,3 4 1 2]] fails column 1.</think> <answer>[[1 2 3 4,3 4 1 2,2 1 4 3,4 3 2 1]]"
    "</answer>",
    "<think>...</think>\n<answer>\n[[1 2 3 4, 3 4 1 2, 2 1 4 3, 4 3 2 1]]\n</answer>",
])
def test_parse_reads_synlogics_answer_format(text):
    assert parse.parse("futoshiki", text, "stop", n=4) == ([[1, 2, 3, 4], [3, 4, 1, 2], [2, 1, 4, 3], [4, 3, 2, 1]], "ok")


# ---------------------------------------------------------------- a run on a fake engine


class _Tok:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "<chat>" + messages[0]["content"] + "</chat>"


def _fake_vllm(calls):
    mod = types.ModuleType("vllm")
    mod.__version__ = "0.0.fake"

    class SamplingParams:
        def __init__(self, **kw):
            self.kw = kw

    class LLM:
        def __init__(self, **kw):
            calls["llm"] = kw

        def get_tokenizer(self):
            return _Tok()

        def generate(self, texts, params):
            calls.setdefault("texts", []).extend(texts)
            calls.setdefault("params", []).extend(p.kw for p in params)
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(
                text="<think>x</think><answer>[[1 2,2 1]]</answer>", finish_reason="stop", token_ids=[1])])
                for _ in params]

    mod.LLM, mod.SamplingParams = LLM, SamplingParams
    return mod


@pytest.mark.parametrize("model, frame", [("synlogic-7b-16k", "chat"), ("qwen2.5-7b-16k", "plain")])
def test_synlogic_run_on_fake_vllm(monkeypatch, tmp_path, model, frame):
    calls = {}
    monkeypatch.setitem(sys.modules, "vllm", _fake_vllm(calls))
    monkeypatch.setattr(config, "RESPONSES_DIR", tmp_path / "responses")
    monkeypatch.setattr(sys, "argv", ["run_vllm.py", "--model", model, "--machine", "modal_l40s", "--items",
                                      str(FUT_SYN), str(FUT_RG), "--prompt", "synlogic", "--limit", "2"])
    run_vllm.main()
    first = items.read_jsonl(FUT_SYN)[0]
    user = prompts.synlogic_prompt(first)
    expected = "<chat>" + user + "</chat>" if frame == "chat" else prompts.PLAIN_FRAME.format(text=user)
    assert calls["texts"][0] == expected
    assert calls["llm"]["max_model_len"] == 18432 and all(p["max_tokens"] <= 16384 for p in calls["params"])
    for stem in ("futoshiki_synlogic_eval_pilot", "futoshiki_reasoning_gym_eval_pilot"):
        recs = items.read_jsonl(tmp_path / "responses" / model / f"{stem}_synlogic.jsonl")
        assert len(recs) == 2
        assert all(r["prompt_version"] == "synlogic" and r["wrapper_version"] == "s1" and "prefill" not in r
                   for r in recs)


def test_run_refuses_synlogic_for_countdown(monkeypatch, tmp_path):
    calls = {}
    monkeypatch.setitem(sys.modules, "vllm", _fake_vllm(calls))
    monkeypatch.setattr(config, "RESPONSES_DIR", tmp_path / "responses")
    monkeypatch.setattr(sys, "argv", ["run_vllm.py", "--model", "countdown-rl-3b", "--items", str(CD),
                                      "--prompt", "synlogic"])
    with pytest.raises(SystemExit, match="only for futoshiki"):
        run_vllm.main()
    assert "llm" not in calls
