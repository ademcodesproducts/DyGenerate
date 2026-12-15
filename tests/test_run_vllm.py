"""run_vllm.py without vLLM: sampling arguments, stop strings, machine profiles, and a full run on a fake engine."""

import sys
import types

import pytest

import config
import items
import prompts
import run_vllm

CONTRACT_FIELDS = {
    "item_id", "model", "hf_id", "revision", "prompt_version", "wrapper_version", "item_file", "sample",
    "text", "finish_reason", "gen_tokens", "max_new_tokens", "stop", "machine", "dtype", "vllm",
}  # docs/CONTRACTS.md section 2


@pytest.mark.parametrize("model", list(config.MODELS))
def test_stop_strings_follow_the_prompt_format(model):
    cfg = config.MODELS[model]
    expected = ["\nUser:"] if cfg["format"] == "plain" else []
    assert run_vllm.stop_strings(cfg) == expected


def test_plain_stop_matches_the_plain_frame():
    """The stop string is the frame's own turn marker, so a base model stops where a new user turn would start."""
    framed = prompts.format_for_model("Q", {"format": "plain"})
    assert framed.endswith("\nAssistant:")
    for stop in run_vllm.PLAIN_STOP:
        assert stop in framed  # the marker of the user turn the frame opens with


def test_sampling_kwargs_plain_and_chat():
    plain = run_vllm.sampling_kwargs(config.MODELS["qwen2.5-7b"], "item-1", 4, prompt_len=500)
    chat = run_vllm.sampling_kwargs(config.MODELS["qwen2.5-7b-instruct"], "item-1", 4, prompt_len=500)
    assert plain == {
        "n": 4,
        "temperature": config.SAMPLING["temperature"],
        "top_p": config.SAMPLING["top_p"],
        "max_tokens": 8192,
        "seed": run_vllm.request_seed("item-1", config.SAMPLING["seed"]),
        "stop": ["\nUser:"],
    }
    assert chat == {**plain, "stop": []}


def test_sampling_kwargs_shrink_max_tokens_for_long_prompts():
    cfg = config.MODELS["qwen2.5-7b-instruct"]  # max_model_len 10240, max_new_tokens 8192
    kw = run_vllm.sampling_kwargs(cfg, "x", 1, prompt_len=3000)
    assert kw["max_tokens"] == 10240 - 3000 - 8


def test_stop_list_is_a_fresh_copy():
    a = run_vllm.stop_strings({"format": "plain"})
    a.append("junk")
    assert run_vllm.PLAIN_STOP == ["\nUser:"]


def test_model_config_default_is_the_registry():
    for model in config.MODELS:
        assert run_vllm.model_config(model) == config.MODELS[model]


def test_model_config_with_modal_profile():
    cfg = run_vllm.model_config("r1-distill-qwen-7b", "modal_l40s")
    assert cfg["machine"] == "modal_l40s"
    assert cfg["dtype"] == "bfloat16"
    assert cfg["tensor_parallel_size"] == 1
    # token budgets stay the model's own, so runs on different machines are comparable
    assert cfg["max_model_len"] == config.MODELS["r1-distill-qwen-7b"]["max_model_len"]
    assert cfg["max_new_tokens"] == config.MODELS["r1-distill-qwen-7b"]["max_new_tokens"]
    assert "max_model_len_limit" not in cfg
    assert config.MODELS["r1-distill-qwen-7b"]["machine"] == "kaggle_t4x2"  # registry untouched


@pytest.mark.parametrize("model", list(config.MODELS))
def test_every_model_fits_the_modal_profile(model):
    run_vllm.model_config(model, "modal_l40s")


def test_model_config_rejects_a_model_over_the_limit(monkeypatch):
    monkeypatch.setitem(config.MODELS, "huge", {**config.MODELS["qwen2.5-7b"], "max_model_len": 65536})
    with pytest.raises(ValueError):
        run_vllm.model_config("huge", "modal_l40s")
    # an explicit --max-model-len under the limit is allowed
    assert run_vllm.model_config("huge", "modal_l40s", max_model_len=16384)["max_model_len"] == 16384


# ---------------------------------------------------------------- a full run on a fake vllm


class _FakeTokenizer:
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
            return _FakeTokenizer()

        def generate(self, texts, params):
            calls.setdefault("params", []).extend(p.kw for p in params)
            out = []
            for p in params:
                outputs = [
                    types.SimpleNamespace(text=f"answer {k}", finish_reason="stop", token_ids=[1, 2, 3])
                    for k in range(p.kw["n"])
                ]
                out.append(types.SimpleNamespace(outputs=outputs))
            return out

    mod.LLM, mod.SamplingParams = LLM, SamplingParams
    return mod


def _item(i):
    return {
        "id": f"futoshiki-test-{i}",
        "wrapper_version": "w1",
        "prompt_native": f"native prompt {i}",
        "prompt_canonical": f"canonical prompt {i}",
    }


def _run(monkeypatch, tmp_path, calls, argv):
    monkeypatch.setitem(sys.modules, "vllm", _fake_vllm(calls))
    monkeypatch.setattr(config, "RESPONSES_DIR", tmp_path / "responses")
    monkeypatch.setattr(sys, "argv", ["run_vllm.py", *argv])
    run_vllm.main()


def test_full_run_on_fake_vllm(monkeypatch, tmp_path):
    item_file = tmp_path / "futoshiki_synlogic_eval_smoke.jsonl"
    items.write_jsonl(item_file, [_item(i) for i in range(3)])
    argv = ["--model", "qwen2.5-7b", "--machine", "modal_l40s", "--items", str(item_file),
            "--prompt", "native", "canonical", "--limit", "2"]
    calls = {}
    _run(monkeypatch, tmp_path, calls, argv)

    assert calls["llm"]["dtype"] == "bfloat16" and calls["llm"]["tensor_parallel_size"] == 1
    assert all(kw["stop"] == ["\nUser:"] for kw in calls["params"])
    out_dir = tmp_path / "responses" / "qwen2.5-7b"
    for version in ("native", "canonical"):
        recs = items.read_jsonl(out_dir / f"futoshiki_synlogic_eval_smoke_{version}.jsonl")
        assert [r["item_id"] for r in recs] == ["futoshiki-test-0", "futoshiki-test-1"]  # --limit 2, 1 sample
        for r in recs:
            assert set(r) == CONTRACT_FIELDS
            assert r["prompt_version"] == version and r["stop"] == ["\nUser:"] and r["vllm"] == "0.0.fake"
            assert r["machine"] == "modal_l40s" and r["dtype"] == "bfloat16"
    logs = items.read_jsonl(out_dir / "run_log.jsonl")
    assert [(log["prompt_version"], log["items"]) for log in logs] == [("native", 2), ("canonical", 2)]
    assert all(log["machine"] == "modal_l40s" and log["dtype"] == "bfloat16" and log["stop"] == ["\nUser:"]
               for log in logs)

    # rerun: everything is done, nothing is generated again
    calls2 = {}
    _run(monkeypatch, tmp_path, calls2, argv)
    assert calls2.get("params", []) == []
    assert len(items.read_jsonl(out_dir / "futoshiki_synlogic_eval_smoke_native.jsonl")) == 2
    assert [log["items"] for log in items.read_jsonl(out_dir / "run_log.jsonl")][-2:] == [0, 0]


def test_chat_model_run_has_no_stop(monkeypatch, tmp_path):
    item_file = tmp_path / "futoshiki_synlogic_eval_smoke.jsonl"
    items.write_jsonl(item_file, [_item(0)])
    calls = {}
    _run(monkeypatch, tmp_path, calls, ["--model", "qwen2.5-7b-instruct", "--items", str(item_file),
                                        "--prompt", "canonical"])
    assert calls["llm"]["dtype"] == "half"  # no --machine: the registry's Kaggle profile
    rec = items.read_jsonl(tmp_path / "responses" / "qwen2.5-7b-instruct"
                           / "futoshiki_synlogic_eval_smoke_canonical.jsonl")[0]
    assert rec["stop"] == [] and rec["machine"] == "kaggle_t4x2" and rec["dtype"] == "half"


# ---------------------------------------------------------------- GEN-4: vLLM settings in run_log


def test_vllm_env_keeps_vllm_settings_and_drops_secrets():
    env = {
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "VLLM_API_KEY": "secret",
        "VLLM_HF_TOKEN": "secret",
        "HF_HOME": "/x",
        "PATH": "/bin",
    }
    assert run_vllm.vllm_env(env) == {"VLLM_USE_FLASHINFER_SAMPLER": "0"}


def test_run_log_records_the_vllm_env(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "0")
    item_file = tmp_path / "futoshiki_synlogic_eval_smoke.jsonl"
    items.write_jsonl(item_file, [_item(0)])
    _run(monkeypatch, tmp_path, {}, ["--model", "qwen2.5-7b-instruct", "--machine", "modal_l40s",
                                     "--items", str(item_file), "--prompt", "canonical"])
    log = items.read_jsonl(tmp_path / "responses" / "qwen2.5-7b-instruct" / "run_log.jsonl")[-1]
    assert log["vllm_env"]["VLLM_USE_FLASHINFER_SAMPLER"] == "0"
