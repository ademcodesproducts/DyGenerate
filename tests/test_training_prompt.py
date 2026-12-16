"""GEN-7: the "training" prompt version (the exposed Countdown model's own training prompt), with fake tokenizers.

No vLLM, no Modal, no network. The expected text below is what the real tokenizers of
philschmid/qwen-2.5-3b-r1-countdown (revision 099c0f8) and Qwen/Qwen2.5-3B-Instruct render for this item, checked
once by hand (docs/training_prompt.md); the fake tokenizer reproduces the Qwen2.5 (ChatML) template.
"""

import sys
import types

import pytest

import config
import items
import parse
import prompts
import run_vllm

ITEM_FILE = config.ROOT / "items" / "countdown_tinyzero_eval_pilot.jsonl"
SHARED = ("native", "canonical")

EXPECTED = (
    "<|im_start|>system\nYou are a helpful assistant. You first thinks about the reasoning process in the mind and "
    "then provides the user with the answer.<|im_end|>\n<|im_start|>user\nUsing the numbers [47, 61, 62], create an "
    "equation that equals 46. You can use basic arithmetic operations (+, -, *, /) one or multiple times but each "
    "number can only be used once. Show your work in <think> </think> tags. And return the final equation in "
    "<answer> </answer> tags, for example <answer> (1 + 2) / 3 </answer>. Think step by step inside <think> tags."
    "<|im_end|>\n<|im_start|>assistant\nLet me solve this step by step.\n<think>"
)


class ChatMLTokenizer:
    """The Qwen2.5 chat template for messages that include a system message (no default system is added)."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False,
                            continue_final_message=False):
        out = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if continue_final_message:
            out = out[: -len("<|im_end|>\n")]
        if add_generation_prompt:
            out += "<|im_start|>assistant\n"
        return out


def first_item():
    it = items.read_jsonl(ITEM_FILE)[0]
    assert it["puzzle"] == {"numbers": [47, 61, 62], "target": 46}  # the item EXPECTED was rendered for
    return it


def test_rendered_text_matches_the_real_tokenizers():
    assert prompts.training_prompt(first_item(), ChatMLTokenizer()) == EXPECTED


def test_same_as_the_training_scripts_construction():
    """run_r1_grpo.py renders [system, user, assistant prefill] with continue_final_message=True."""
    it, tok = first_item(), ChatMLTokenizer()
    script = tok.apply_chat_template(
        prompts.training_messages(it) + [{"role": "assistant", "content": prompts.TRAINING_PREFILL}],
        tokenize=False, continue_final_message=True,
    )
    assert script == prompts.training_prompt(it, tok)


def test_built_from_the_puzzle_only():
    it = first_item()
    stripped = {"task": "countdown", "puzzle": it["puzzle"]}  # no native text, no stored prompts
    assert prompts.training_prompt(stripped, ChatMLTokenizer()) == EXPECTED
    other = {"task": "countdown", "puzzle": {"numbers": [3, 5, 7, 11, 13], "target": 100}}
    assert "Using the numbers [3, 5, 7, 11, 13], create an equation that equals 100." in prompts.training_prompt(
        other, ChatMLTokenizer())


def test_refused_for_futoshiki():
    with pytest.raises(ValueError, match="only for Countdown"):
        prompts.training_messages({"task": "futoshiki", "puzzle": {}})


def test_only_flagged_models_accept_training():
    flagged = [m for m, cfg in config.MODELS.items() if cfg.get("training_prompt")]
    assert flagged == ["countdown-rl-3b-4k"]
    for model, cfg in config.MODELS.items():
        run_vllm.check_prompt_versions(model, cfg, list(SHARED))  # every model takes the shared versions
        if model in flagged:
            run_vllm.check_prompt_versions(model, cfg, ["training"])
        else:
            with pytest.raises(ValueError, match="only for models with 'training_prompt'"):
                run_vllm.check_prompt_versions(model, cfg, ["native", "training"])
    with pytest.raises(ValueError, match="unknown prompt version"):
        run_vllm.check_prompt_versions("countdown-rl-3b-4k", config.MODELS["countdown-rl-3b-4k"], ["fancy"])


@pytest.mark.parametrize("value", ["False", "true", 1, "yes"])
def test_flag_must_be_exactly_true(value):
    cfg = {**config.MODELS["countdown-rl-3b"], "training_prompt": value}
    with pytest.raises(ValueError, match="only for models with 'training_prompt'"):
        run_vllm.check_prompt_versions("countdown-rl-3b", cfg, ["training"])


def test_training_is_never_a_default():
    assert run_vllm.default_prompt_versions() == list(SHARED)
    assert config.PROMPT_VERSIONS == ["native", "canonical", "training"]


@pytest.mark.parametrize("model", list(config.MODELS))
def test_every_other_model_and_prompt_is_unchanged(model):
    """native and canonical text is exactly format_for_model's (unchanged by GEN-7), with no prefill."""
    cfg = config.MODELS[model]
    task_file = "countdown_tinyzero" if cfg["task"] == "countdown" else "futoshiki_synlogic"
    tok = ChatMLTokenizer()
    for it in items.read_jsonl(config.ROOT / "items" / f"{task_file}_eval_smoke.jsonl")[:3]:
        for version in SHARED:
            text, prefill = run_vllm.prompt_text(it, version, cfg, tok)
            assert text == prompts.format_for_model(it[f"prompt_{version}"], cfg, tok)
            assert prefill is None
            assert run_vllm.wrapper_version(it, version) == it["wrapper_version"] == prompts.WRAPPER_VERSION


# ---------------------------------------------------------------- a full run on a fake engine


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
            return ChatMLTokenizer()

        def generate(self, texts, params):
            calls.setdefault("texts", []).extend(texts)
            body = " 47 + 61 = 108, 108 - 62 = 46 </think>\n<answer> (47 + 61) - 62 = 46 </answer>"
            return [types.SimpleNamespace(outputs=[
                types.SimpleNamespace(text=body, finish_reason="stop", token_ids=[1, 2, 3]) for _ in range(p.kw["n"])
            ]) for p in params]

    mod.LLM, mod.SamplingParams = LLM, SamplingParams
    return mod


def _run(monkeypatch, tmp_path, calls, argv):
    monkeypatch.setitem(sys.modules, "vllm", _fake_vllm(calls))
    monkeypatch.setattr(config, "RESPONSES_DIR", tmp_path / "responses")
    monkeypatch.setattr(sys, "argv", ["run_vllm.py", *argv])
    run_vllm.main()


def test_training_run_on_fake_vllm(monkeypatch, tmp_path):
    calls = {}
    _run(monkeypatch, tmp_path, calls, ["--model", "countdown-rl-3b-4k", "--machine", "modal_l40s",
                                        "--items", str(ITEM_FILE), "--prompt", "training", "--limit", "2"])
    assert calls["texts"][0] == EXPECTED
    out_dir = tmp_path / "responses" / "countdown-rl-3b-4k"
    recs = items.read_jsonl(out_dir / "countdown_tinyzero_eval_pilot_training.jsonl")
    assert len(recs) == 2 * config.ITEM_COUNTS["pilot"]["samples"]
    for r in recs:
        assert r["prompt_version"] == "training" and r["wrapper_version"] == prompts.TRAINING_WRAPPER_VERSION
        assert r["prefill"] == "Let me solve this step by step.\n<think>"
        assert not r["text"].startswith("Let me solve")  # the record holds only the generated text
    log = items.read_jsonl(out_dir / "run_log.jsonl")[-1]
    assert log["prefill"] == prompts.TRAINING_PREFILL and log["prompt_source"] == prompts.TRAINING_SOURCE


def test_run_refuses_training_for_an_unflagged_model(monkeypatch, tmp_path):
    calls = {}
    with pytest.raises(SystemExit, match="training_prompt"):
        _run(monkeypatch, tmp_path, calls, ["--model", "countdown-rl-3b", "--items", str(ITEM_FILE),
                                            "--prompt", "native", "training"])
    assert "llm" not in calls  # refused before the model is loaded
    assert not (tmp_path / "responses").exists()


def test_shared_prompt_records_have_no_prefill(monkeypatch, tmp_path):
    calls = {}
    _run(monkeypatch, tmp_path, calls, ["--model", "countdown-rl-3b-4k", "--items", str(ITEM_FILE),
                                        "--prompt", "native", "--limit", "1"])
    rec = items.read_jsonl(tmp_path / "responses" / "countdown-rl-3b-4k"
                           / "countdown_tinyzero_eval_pilot_native.jsonl")[0]
    assert "prefill" not in rec and rec["wrapper_version"] == prompts.WRAPPER_VERSION
    assert "prefill" not in items.read_jsonl(tmp_path / "responses" / "countdown-rl-3b-4k" / "run_log.jsonl")[-1]


# ---------------------------------------------------------------- parse.py on responses that start inside <think>


@pytest.mark.parametrize("text, finish, answer, status", [
    # the usual case: reasoning, </think>, then the answer in the training format ("= target" included)
    (" 47 + 61 = 108, 108 - 62 = 46 </think>\n<answer> (47 + 61) - 62 = 46 </answer>", "stop",
     "(47 + 61) - 62", "ok"),
    # a draft answer inside the reasoning never counts once </think> is there
    ("try <answer> 47 * 61 </answer> no </think>\n<answer> 47 + 61 - 62 </answer>", "stop", "47 + 61 - 62", "ok"),
    # </think> with no answer after it: the draft inside the reasoning does not count
    ("<answer> 47 + 61 - 62 </answer> </think>\nI could not do it.", "stop", None, "no_answer"),
    # never closes <think> (as for any model without </think>, the whole text is read)
    (" so the answer is <answer> 47 + 61 - 62 </answer>", "stop", "47 + 61 - 62", "ok"),
    # cut off inside the reasoning
    (" 47 + 61 = 108, then", "length", None, "truncated"),
])
def test_parse_handles_responses_that_start_inside_think(text, finish, answer, status):
    assert parse.parse("countdown", text, finish) == (answer, status)
