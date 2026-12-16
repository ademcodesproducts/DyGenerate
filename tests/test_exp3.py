"""No cloud client, training packages, credentials, network or weights needed."""

import importlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

import train_grpo as t


@pytest.fixture
def remote(monkeypatch):
    sdk = MagicMock()
    sdk.is_local.return_value = False
    app = sdk.App.return_value
    app.function.side_effect = lambda **kw: lambda fn: fn
    app.local_entrypoint.side_effect = lambda: lambda fn: fn
    monkeypatch.setitem(sys.modules, "modal", sdk)
    monkeypatch.delitem(sys.modules, "modal_train", raising=False)
    module = importlib.import_module("modal_train")
    yield module
    sys.modules.pop("modal_train", None)


def test_pool():
    pool = t.load_pool()
    assert len(pool["dev"]) == 800
    train = t.schedule(pool["train"])
    assert len(train) == 1200
    assert [it["params"]["size"] for it in train] == [3, 4] * 600
    assert all(it["generator"] == t.HOME for it in train)
    assert all(
        it["seed"] >= max(b for _, b in t.config.SEED_RANGES.values()) for it in train
    )
    assert t.plan("positive")["updates"] == 150
    assert t.plan("diluted")["general_tokens"] == 99 * t.TASK
    assert t.plan("positive")["seed"] == t.plan("diluted")["seed"]
    assert all(it["prompt_canonical"].startswith("Numbers:") for it in pool["dev"])
    with pytest.raises(ValueError):
        t.plan("other")


def test_pool_duplicate(tmp_path):
    r = t.items.read_jsonl(t.POOL)[0]
    path = tmp_path / "bad.jsonl"
    t.items.write_jsonl(path, [r, r])
    with pytest.raises(ValueError, match="duplicate"):
        t.load_pool(path)


def test_rewards_and_loops():
    p = {"numbers": [2, 3, 4], "target": 10}
    assert t.reward(p, "<answer>2*3+4</answer>") == 1
    assert t.reward(p, "<answer>2*3+4</answer>", True) == 1
    assert t.reward(p, "<answer>2*3+4") == 1
    assert not t.reward(p, "<answer>2*3+4", True)
    assert not t.reward(p, "<answer>10</answer>")
    assert not t.reward(p, r"\boxed{2*3+4}")
    assert t.looped(list(range(32)) * 3)
    assert not t.looped(list(range(96)))


def test_pipeline_audit(tmp_path):
    train = t.schedule(t.load_pool()["train"])[:25]
    records = [
        {
            "item_id": it["id"],
            "texts": ["bad"] * 4,
            "rewards": [0] * 4,
            "lengths": [2] * 4,
            "truncated": [False] * 4,
        }
        for it in train
    ]
    s = {"step": 1}
    t.atomic(tmp_path / "step-0001.json", {"records": records})
    t.audit(tmp_path, train, s)
    assert s["audit_agreements"] == 100
    records[0]["rewards"][0] = 1
    t.atomic(tmp_path / "step-0001.json", {"records": records})
    with pytest.raises(ValueError, match="disagrees"):
        t.audit(tmp_path, train, s)


def test_gate():
    d = pd.DataFrame(
        [
            {
                "item_id": it["id"],
                "generator": it["generator"],
                "model": m,
                "size": it["params"]["size"],
                "correct": int(i % 10 == 0 and m == "H"),
                "parse_status": "ok",
                "loop": False,
            }
            for i, it in enumerate(t.development("positive"))
            for m in ("C", "H")
        ]
    )
    d["correct_lenient"] = d.correct
    s = {
        "step": 100,
        "mixed": 25,
        "groups": 100,
        "effective": 20,
        "audit_agreements": 100,
    }
    result = t.report(d, s)
    assert result["numeric_pass"] and result["gain"] == pytest.approx(0.10)
    short = t.report(d, dict(s, step=99, stop_reason="evaluation reserve"))
    assert short["verdict"] == "inconclusive (budget)" and not short["numeric_pass"]
    assert short["completed_updates"] == 99
    unmixed = t.report(d, dict(s, step=38, stop_reason="no mixed rewards", mixed=0))
    assert (
        unmixed["verdict"] == "hold (no mixed rewards)" and not unmixed["numeric_pass"]
    )
    assert not t.report(d, dict(s, mixed=9))["numeric_pass"]
    d.loc[d.model == "C", "loop"] = True
    assert not t.report(d, s)["numeric_pass"]
    with pytest.raises(ValueError):
        t.report(d.iloc[1:], s)


def test_projection_and_budgets(remote):
    t.check_projection(5, 0, 0.1, 100)
    with pytest.raises(TimeoutError):
        t.check_projection(15, 0, 0.1, 100)
    for stage, cap in [("positive3bA", 6), ("diluted", 8)]:
        total = remote.budget(stage)
        assert (total + 180) * remote.RATE / 3600 <= cap
        for deadline in (float("nan"), float("inf"), 0, total * 2):
            with pytest.raises(TimeoutError):
                remote.remaining(stage, "train", deadline, 0)
    with pytest.raises(ValueError, match="only positive3bA"):
        remote.preflight("diluted", "diluted-8USD", "", set())
    with pytest.raises(ValueError, match="tracked"):
        remote.preflight("positive3bA", "positive3bA-6USD", "", set())


def test_persistent_deadline(remote, monkeypatch, tmp_path):
    monkeypatch.setattr(remote, "WORK", str(tmp_path))
    monkeypatch.setattr(remote.time, "time", lambda: 100.0)
    run = MagicMock(return_value=0)
    monkeypatch.setattr(remote.modal_sync, "run_with_commits", run)
    root = tmp_path / "positive3bA"
    root.mkdir()
    t.atomic(root / "trained.json", {"step": 38, "stop_reason": "no mixed rewards"})
    remote.worker("positive3bA", "train", 4000.0, "abc")
    assert run.call_args.args[-1] == 4000 - 660
    remote.worker("positive3bA", "train", 4000.0, "abc")
    assert run.call_count == 1
    with pytest.raises(RuntimeError, match="identity"):
        remote.worker("positive3bA", "train", 4100.0, "abc")
    run.return_value = None
    with pytest.raises(RuntimeError, match="timed out"):
        remote.worker("positive3bA", "A", 4000.0, "abc")
    assert not (tmp_path / "positive3bA" / "A.done").exists()
    result = json.loads((tmp_path / "positive3bA" / "report.json").read_text())
    assert result["reason"] == "timeout" and not result["numeric_pass"]
    assert result["verdict"] == "hold (no mixed rewards)"


def test_zero_step_worker(remote, monkeypatch, tmp_path):
    monkeypatch.setattr(remote, "WORK", str(tmp_path))
    monkeypatch.setattr(remote.time, "time", lambda: 100.0)
    root = tmp_path / "positive3bA"

    def stop(*args):
        t.atomic(
            root / "trained.json", {"step": 0, "stop_reason": "evaluation reserve"}
        )
        return 0

    monkeypatch.setattr(remote.modal_sync, "run_with_commits", stop)
    remote.incomplete_report(tmp_path, "C", "exit 1")
    assert "budget" not in json.loads((tmp_path / "report.json").read_text())["verdict"]
    for _ in range(2):
        result = remote.worker("positive3bA", "train", 4000.0, "abc")
        assert result["evaluation_skipped"] and not result["numeric_pass"]
        assert result["verdict"] == "inconclusive (budget)"
        assert "parent" in result["interpretation"]


def test_stage_machine(remote, monkeypatch):
    class Ledger(dict):
        def put(self, key, value, skip_if_exists=False):
            if skip_if_exists and key in self:
                return False
            self[key] = value
            return True

    ledger = Ledger({"positive3b-clock": ("old", 0), "positive3b-done-H": True})
    monkeypatch.setattr(remote, "ledger", ledger)
    monkeypatch.setattr(remote, "preflight", lambda *a: "abc")
    fit, evaluate = MagicMock(), MagicMock()
    monkeypatch.setattr(remote, "fit", fit)
    monkeypatch.setattr(remote, "evaluate", evaluate)
    evaluate.with_options.return_value.remote.return_value = {"numeric_pass": False}
    fit.with_options.return_value.remote.side_effect = [RuntimeError("failed"), None]
    with pytest.raises(RuntimeError, match="failed"):
        remote.main("positive3bA", "stub")
    deadline = ledger["positive3bA-clock"]
    with pytest.raises(RuntimeError, match="clock"):
        remote.main("positive3bA", "stub")
    remote.main("positive3bA", "stub", resume=True)
    assert deadline == ledger["positive3bA-clock"]
    assert ledger["positive3b-clock"] == ("old", 0)
    assert evaluate.with_options.return_value.remote.call_count == 1
    assert evaluate.with_options.return_value.remote.call_args.args[1] == "A"
    with pytest.raises(ValueError, match="only positive3bA"):
        remote.main("diluted", "stub")

    ledger.clear()
    evaluate.reset_mock()
    fit.with_options.return_value.remote.side_effect = None
    fit.with_options.return_value.remote.return_value = {
        "evaluation_skipped": True,
        "numeric_pass": False,
    }
    remote.main("positive3bA", "stub")
    with pytest.raises(RuntimeError, match="already complete"):
        remote.main("positive3bA", "stub", resume=True)
    evaluate.with_options.return_value.remote.assert_not_called()
    assert not ledger["positive3bA-pass"]


@pytest.fixture
def training_stubs(monkeypatch):
    # Real controller, synthetic optimizer and tensors. Never generate or load weights.
    torch, peft, trl, hf = (MagicMock() for _ in range(4))
    for name, obj in [
        ("torch", torch),
        ("peft", peft),
        ("trl", trl),
        ("trl.trainer", trl.trainer),
        ("trl.trainer.utils", trl.trainer.utils),
        ("transformers", hf),
    ]:
        monkeypatch.setitem(sys.modules, name, obj)
    saved = {}

    def save(obj, path):
        saved.update(obj)
        path.write_bytes(b"stub")

    torch.save.side_effect = save
    torch.load.return_value = saved
    step = MagicMock(return_value=([{"rewards": [0, 0, 0, 1]}] * 4, 512, 1.0, 0.005))
    monkeypatch.setattr(t, "grpo_step", step)
    monkeypatch.setattr(t, "audit", MagicMock())
    return step, torch, trl, peft


@pytest.mark.parametrize(
    ("startup", "seconds", "expected"), [(480, 45, 150), (900, 45, 145), (480, 50, 138)]
)
def test_updates_that_fit(
    training_stubs, monkeypatch, tmp_path, startup, seconds, expected
):
    step = training_stubs[0]
    clock = [startup]
    monkeypatch.setattr(t, "time", SimpleNamespace(time=lambda: clock[0]))

    def update(*args, **kwargs):
        clock[0] += seconds
        return [{"rewards": [0, 0, 0, 1]}] * 2, 512, 1.0, 0.005

    step.side_effect = update
    t.train(t.plan("positive"), tmp_path, 8127 - t.FINAL_RESERVE)
    summary = json.loads((tmp_path / "trained.json").read_text())
    assert summary["step"] == step.call_count == expected
    assert clock[0] + t.EXPORT_SECONDS * t.MARGIN + t.FINAL_RESERVE <= 8127
    if expected < 150:
        assert summary["stop_reason"] == "evaluation reserve"
        assert (
            clock[0] + (seconds + t.EXPORT_SECONDS) * t.MARGIN + t.FINAL_RESERVE > 8127
        )


def test_train_resume(monkeypatch, tmp_path, training_stubs):
    step, torch, trl, peft = training_stubs
    p = dict(t.plan("positive"), updates=2)
    t.train(p, tmp_path, t.time.time() + 600)
    assert (
        step.call_count == 2
        and step.call_args.args[5] is trl.trainer.utils.selective_log_softmax
    )
    t.train(p, tmp_path, t.time.time() + 600)
    assert step.call_count == 2
    assert (
        len(step.call_args.args[3]) == 2 and step.call_args.kwargs["max_tokens"] == 512
    )
    assert torch.optim.AdamW.call_args.kwargs["lr"] == 1.5e-5
    assert set(peft.LoraConfig.call_args.kwargs["target_modules"]) == {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }
    assert json.loads((tmp_path / "trained.json").read_text())["tokens"] == 1024
    early = tmp_path / "early"
    early.mkdir()
    t.train(p, early, t.time.time() + 205)
    assert json.loads((early / "trained.json").read_text())["step"] == 0
    assert (
        json.loads((early / "trained.json").read_text())["stop_reason"]
        == "evaluation reserve"
    )
    assert step.call_count == 2
    assert not (early / "policy").exists()
    partial = tmp_path / "partial"
    partial.mkdir()
    monkeypatch.setattr(
        t, "fits_positive", lambda plan, progress, now, deadline: progress["step"] < 1
    )
    t.train(p, partial, t.time.time() + 600)
    assert json.loads((partial / "trained.json").read_text())["step"] == 1
    assert step.call_count == 3
    with pytest.raises(ValueError, match="manifest"):
        t.train(dict(p, seed=0), tmp_path, t.time.time() + 600)


def test_stub_eval(monkeypatch, tmp_path):
    monkeypatch.setattr(t.config, "MODELS", {})
    monkeypatch.setattr(t.config, "RESPONSES_DIR", tmp_path / "responses")
    monkeypatch.setattr(t.config, "SAMPLING", dict(t.config.SAMPLING))
    monkeypatch.setattr(sys, "argv", [])
    tok = MagicMock()
    tok.encode.return_value = []
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: tok)
        ),
    )

    def fake(model, file, versions, directory):
        assert versions == ["canonical"]
        rows = [
            {
                "item_id": it["id"],
                "model": model,
                "gen_tokens": 3,
                "text": "bad",
                "sample": 0,
                "prompt_version": "canonical",
                "finish_reason": "stop",
            }
            for it in t.items.read_jsonl(file)
        ]
        t.items.write_jsonl(
            tmp_path / "responses" / model / "dev_canonical.jsonl", rows
        )

        yield "canonical"

    monkeypatch.setattr(t, "generate_versions", fake)
    with pytest.raises(RuntimeError, match="frozen parent"):
        t.evaluate(t.plan("positive"), tmp_path, "C")
    t.atomic(
        tmp_path / "trained.json",
        {
            "step": 100,
            "mixed": 1,
            "groups": 25,
            "effective": 1,
            "audit_agreements": 100,
        },
    )
    train = t.load_pool()["train"][:25]
    records = [
        {
            "item_id": it["id"],
            "texts": ["bad"] * 4,
            "rewards": [0] * 4,
            "lengths": [1] * 4,
            "truncated": [False] * 4,
        }
        for it in train
    ]
    t.atomic(tmp_path / "step-0001.json", {"records": records})
    t.audit(tmp_path, train, {"step": 1})
    t.evaluate(t.plan("positive"), tmp_path, "H")
    result = json.loads((tmp_path / "report.json").read_text())
    assert not result["numeric_pass"]
    assert "only these settings" in result["interpretation"]
    audit = result["manual_audit"]
    assert len({(r["item_id"], r["sample"]) for r in audit}) == 100
    assert all(
        r["puzzle"]["numbers"] and r["text"] == "bad" and r["reward"] == 0
        for r in audit
    )


@pytest.mark.parametrize("version", ["canonical", "training"])
def test_rollout_path(version):
    torch, model, tokenizer, optimizer, softmax = [MagicMock() for _ in range(5)]
    model.generation_config.eos_token_id = [99]
    encoded = tokenizer.return_value.to.return_value
    encoded.input_ids.size.return_value = 5
    tokens = (
        model.generate.return_value.__getitem__.return_value.__getitem__.return_value
    )
    tokens.tolist.return_value = [[1, 99, 0], [2, 3, 99], [1, 99, 0], [1, 2, 3]]
    tokenizer.decode.side_effect = ["bad", "<answer>2*3+4</answer>", "bad", "bad"]
    torch.arange.return_value.__getitem__.return_value.__lt__.return_value = MagicMock()
    batch = [
        {
            "id": "one",
            "task": "countdown",
            "puzzle": {"numbers": [2, 3, 4], "target": 10},
            "prompt_canonical": "x",
        }
    ]
    tokenizer.apply_chat_template.return_value = "rendered"
    records, count, _, _ = t.grpo_step(
        model,
        tokenizer,
        optimizer,
        batch,
        torch,
        softmax,
        max_tokens=512,
        prompt_version=version,
    )
    assert model.generate.call_args.kwargs["max_new_tokens"] == 512
    import run_vllm

    expected, _ = run_vllm.prompt_text(batch[0], version, {"format": "chat"}, tokenizer)
    assert tokenizer.call_args.args[0] == [expected]
    assert count == 10
    assert records[0]["rewards"] == [0, 1, 0, 0]
    assert records[0]["truncated"] == [False, False, False, True]
    assert softmax.call_count == 2
    model.disable_adapter.assert_called_once()
    optimizer.step.assert_called_once()


def test_background_token_accounting():
    torch, model, optimizer = [MagicMock() for _ in range(3)]
    stream = iter([([1, 2, 3, 4], [-100, -100, 3, 4])] * 3)
    assert t.background(model, optimizer, stream, 5, torch) == 3
    labels = torch.tensor.call_args.args[0][0]
    assert sum(v != -100 for v in labels) == 5
    optimizer.step.assert_called_once()


def test_stage_specific_cost(remote):
    p = t.plan("positive")
    assert p["updates"] * p["groups"] * p["completions"] * p["max_tokens"] == 614400
    assert 300 + 180 + 1.10 * (614400 / 100 + 180 + 450) < remote.budget("positive")
    assert 600 + 180 + 1.10 * (614400 / 100 + 180 + 900) > remote.budget("positive")
    other = t.plan("diluted")
    assert (other["groups"], other["max_tokens"], other["learning_rate"]) == (
        4,
        256,
        5e-6,
    )
    assert other["target_modules"] == ["q_proj", "v_proj"]


def test_subset_and_projection():
    from collections import Counter

    dev = t.development("positive")
    assert len(dev) == len({r["id"] for r in dev}) == 400
    assert len(t.development("diluted")) == 800
    assert set(
        Counter((r["generator"], r["params"]["size"]) for r in dev).values()
    ) == {100}
    p = t.plan("positive")
    assert t.fits_positive(p, {"step": 0, "elapsed": 0}, 480, 8127 - 495)
    assert t.fits_positive(p, {"step": 0, "elapsed": 0}, 900, 8127 - 495)
    s = {"step": 100, "elapsed": 3000}
    assert t.fits_positive(p, s, 100, 332)
    assert not t.fits_positive(p, s, 100, 330)


def test_short_audit(tmp_path):
    s = {"step": 0}
    t.audit(tmp_path, [], s)
    assert s["audit_agreements"] == 0
    it = t.load_pool()["train"][0]
    row = {
        "item_id": it["id"],
        "texts": ["bad"] * 4,
        "rewards": [0] * 4,
        "lengths": [1] * 4,
        "truncated": [False] * 4,
    }
    t.atomic(tmp_path / "step-0001.json", {"records": [row]})
    s["step"] = 1
    t.audit(tmp_path, [it], s)
    assert s["audit_agreements"] == 4


def test_3b_inputs_and_cost(remote):
    p = t.plan("positive3b")
    assert p["model"] == "Qwen/Qwen2.5-3B-Instruct"
    assert p["revision"] == "aa8e72537993ba99e69dfaafa59ed015b17504d1"
    assert t.development("positive3b") == t.development("positive")
    assert "exp3/positive3b.json" in remote.FILES
    assert remote.budget("positive3b") == 13666
    assert remote.remaining("positive3b", "train", 13666, 0) == 13006
    assert (13666 + 90) * remote.RATE / 3600 < 10
    assert p["updates"] == 125 and p["cap_usd"] == 10
    seconds = (
        p["updates"]
        * p["groups"]
        * p["completions"]
        * p["max_tokens"]
        / p["estimated_tokens_per_second"]
    )
    assert 900 + 1.10 * (seconds + 300 + 600) < 13666
    assert not t.fits_positive(p, {"step": 0, "elapsed": 0}, 0, 420)
    assert t.fits_positive(p, {"step": 0, "elapsed": 0}, 0, 421)
    for stage in ("positive", "positive3b", "diluted"):
        with pytest.raises(ValueError, match="only positive3b"):
            remote.worker(stage, "C", 123, "old")
    remote.volume.reload.assert_not_called()
    with pytest.raises(ValueError, match="acknowledgment"):
        remote.preflight("positive3bA", "positive-6USD", "", set())


def test_3b_training_config(training_stubs, tmp_path):
    step = training_stubs[0]
    hf = sys.modules["transformers"]
    p = dict(t.plan("positive3b"), updates=1)
    t.train(p, tmp_path, t.time.time() + 800)
    assert step.call_args.kwargs["prompt_version"] == "training"
    assert hf.AutoModelForCausalLM.from_pretrained.call_args.args[0] == p["model"]
    assert (
        hf.AutoTokenizer.from_pretrained.call_args.kwargs["revision"] == p["revision"]
    )


def test_dual_prompt_gate(monkeypatch, tmp_path):
    # Real vLLM runner and scorer with synthetic generation and tokenizer.
    import solve

    p = t.plan("positive3b")
    dev = t.development(p["stage"])
    tokenizer = MagicMock()
    tokenizer.apply_chat_template.side_effect = lambda messages, **kw: (
        messages[-1]["content"] + " assistant"
    )
    tokenizer.return_value = {"input_ids": [1]}
    tokenizer.encode.return_value = []
    solutions = {
        t.prompts.training_prompt(it, tokenizer): solve.solve_countdown(**it["puzzle"])
        for it in dev[:50]
    }
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kw: tokenizer)
        ),
    )
    monkeypatch.setattr(t.config, "MODELS", {})
    monkeypatch.setattr(t.config, "RESPONSES_DIR", tmp_path / "responses")
    monkeypatch.setattr(t.config, "SAMPLING", dict(t.config.SAMPLING))
    monkeypatch.setattr(sys, "argv", [])
    llm = MagicMock()
    llm.return_value.get_tokenizer.return_value = tokenizer

    def fake(texts, params):
        if llm.call_count == 2 and not texts[0].endswith(t.prompts.TRAINING_PREFILL):
            primary = json.loads((tmp_path / "report.json").read_text())
            assert (
                primary["evaluation_complete"]
                and primary["secondary_status"] == "pending"
            )
            assert "secondary" not in primary
            assert len(pd.read_csv(tmp_path / "scores.csv")) == 800
        results = []
        for text in texts:
            answer = solutions.get(text, "invalid")
            output = SimpleNamespace(
                text=f"</think><answer>{answer}</answer>",
                finish_reason="stop",
                token_ids=[1],
            )
            results.append(SimpleNamespace(outputs=[output]))
        return results

    llm.return_value.generate.side_effect = fake
    monkeypatch.setitem(
        sys.modules,
        "vllm",
        SimpleNamespace(LLM=llm, SamplingParams=MagicMock(), __version__="stub"),
    )
    t.evaluate(p, tmp_path, "C")
    assert llm.call_args.kwargs["model"] == p["model"]
    assert llm.call_args.kwargs["revision"] == p["revision"]
    assert json.loads((tmp_path / "parent_gate.json").read_text())["passed"]
    assert len(pd.read_csv(tmp_path / "parent.csv")) == 800
    t.atomic(
        tmp_path / "trained.json",
        {
            "step": 125,
            "mixed": 30,
            "groups": 250,
            "effective": 16,
            "audit_agreements": 100,
        },
    )
    t.atomic(tmp_path / "manual_audit.json", [{}] * 100)
    t.evaluate(p, tmp_path, "H")
    assert llm.call_args.kwargs["model"] == str(tmp_path / "policy")
    result = json.loads((tmp_path / "report.json").read_text())
    assert result["primary_prompt"] == "training"
    assert result["settings"]["revision"] == t.REV_3B
    assert result["secondary"]["prompt"] == "canonical"
    assert max(c["accuracy"] for c in result["cells"]) == 0.5
    assert max(c["accuracy"] for c in result["secondary"]["cells"]) == 0
    assert len(pd.read_csv(tmp_path / "scores.csv")) == 1600

    assert result["secondary_status"] == "complete"
    assert llm.call_count == 2
    assert result["phase_seconds"]["H_primary"] > 0
    assert result["phase_seconds"]["H_secondary"] > 0


@pytest.mark.parametrize("exit_code", [None, 1])
def test_secondary_interruption_preserves_primary(
    remote, monkeypatch, tmp_path, exit_code
):
    monkeypatch.setattr(remote, "WORK", str(tmp_path))
    root = tmp_path / "positive3bA"
    root.mkdir()
    progress = {"step": 100, "elapsed": 2500}
    t.atomic(root / "trained.json", progress)
    ticks = iter([70, 2800, 2810, 3110])
    monkeypatch.setattr(
        remote, "time", SimpleNamespace(time=lambda: 100, monotonic=lambda: next(ticks))
    )

    def run(cmd, *args):
        if cmd[3] != "A":
            return 0
        t.atomic(
            root / "report.json",
            {
                "evaluation_complete": True,
                "training": progress,
                "numeric_pass": True,
                "gain": 0.2,
                "secondary_status": "pending",
                "phase_seconds": {"A_primary": 205},
            },
        )
        return exit_code

    monkeypatch.setattr(remote.modal_sync, "run_with_commits", run)
    deadline = remote.time.time() + 4000
    remote.worker("positive3bA", "train", deadline, "abc")
    if exit_code:
        with pytest.raises(RuntimeError, match="failed"):
            remote.worker("positive3bA", "A", deadline, "abc")
    result = remote.worker("positive3bA", "A", deadline, "abc")
    assert result["numeric_pass"] and result["gain"] == 0.2
    assert result["secondary_status"] == ("exit 1" if exit_code else "timeout")
    assert result["phase_seconds"] == {
        "train": 2730,
        "A": 300,
        "A_primary": 205,
        "mean_update": 25,
    }
    assert (root / "A.done").exists()


def test_away_bank_and_budget(remote, training_stubs, tmp_path):
    h, a = t.plan(t.STAGE_3B), t.plan(t.STAGE_A)
    assert {k for k in h if h[k] != a[k]} == {"stage", "cap_usd"}
    assert a["cap_usd"] == 6 and remote.budget(t.STAGE_A) == 8127
    assert remote.remaining(t.STAGE_A, "train", 8127, 0) == 7467
    assert t.development(t.STAGE_A) == t.development(t.STAGE_3B)
    pool = t.schedule(t.training_pool(t.STAGE_A))
    assert len(pool) == 1200 and all(it["generator"] == t.AWAY for it in pool)
    assert [it["params"]["size"] for it in pool] == [3, 4] * 600
    assert {"exp3/away.jsonl", "exp3/positive3bA.json"} <= remote.FILES
    with pytest.raises(ValueError, match="only train"):
        remote.worker(t.STAGE_A, "C", 123, "bad")
    t.train(dict(a, updates=1), tmp_path, t.time.time() + 800)
    assert training_stubs[0].call_args.args[3] == pool[:2]
    assert t.audit.call_args.args[3] == "A"


def test_away_parent_and_comparison(tmp_path, monkeypatch):
    import hashlib

    import compare_exp3 as compare

    home, away = tmp_path / t.STAGE_3B, tmp_path / t.STAGE_A
    home.mkdir()
    away.mkdir()
    dev = t.development(t.STAGE_A)

    def scores(model, version):
        rows = []
        for n, it in enumerate(dev):
            # Lock the same C outcome on every item. Alternate gains by generator.
            exposed = (model == "H" and it["generator"] == t.HOME) or (
                model == "A" and it["generator"] == t.AWAY
            )
            correct = int(n % 100 < (30 if exposed else 10))
            rows.append(
                {
                    "item_id": it["id"],
                    "model": model,
                    "prompt_version": version,
                    "generator": it["generator"],
                    "size": it["params"]["size"],
                    "sample": 0,
                    "correct": correct,
                    "correct_lenient": correct,
                    "parse_status": "ok",
                    "loop": False,
                }
            )
        return pd.DataFrame(rows)

    source = home / "parent.csv"
    pd.concat([scores("C", v) for v in ("training", "canonical")]).to_csv(
        source, index=False
    )
    with pytest.raises(ValueError, match="SHA"):
        t.frozen_parent(away, initialize=True)
    raw = source.read_bytes()
    real_plan = t.plan
    plans = {s: real_plan(s) for s in (t.STAGE_3B, t.STAGE_A)}
    monkeypatch.setattr(t, "PARENT_SHA", hashlib.sha256(raw).hexdigest())
    plans[t.STAGE_A]["parent_sha256"] = t.PARENT_SHA
    monkeypatch.setattr(t, "plan", plans.__getitem__)
    t.frozen_parent(away, initialize=True)
    assert (away / "parent.csv").read_bytes() == raw
    summary = {
        "step": 125,
        "groups": 250,
        "mixed": 50,
        "effective": 40,
        "audit_agreements": 100,
    }
    t.atomic(away / "trained.json", summary)
    t.atomic(away / "manual_audit.json", [{}] * 100)
    monkeypatch.setattr(t.config, "MODELS", {})
    monkeypatch.setattr(t.config, "SAMPLING", dict(t.config.SAMPLING))
    monkeypatch.setattr(t.config, "RESPONSES_DIR", away / "responses")
    monkeypatch.setitem(sys.modules, "transformers", MagicMock())

    def generate(model, file, versions, directory):
        assert model == "A"
        yield from versions

    monkeypatch.setattr(t, "generate_versions", generate)

    def only_a(models, version, *args):
        assert models == ("A",)
        return scores("A", version)

    monkeypatch.setattr(t, "score_version", only_a)
    t.evaluate(t.plan(t.STAGE_A), away, "A")
    assert source.read_bytes() == raw
    frame = pd.concat([scores(m, "training") for m in ("C", "H")])
    report = t.report(frame, summary, t.STAGE_3B)
    report.update(primary_prompt="training", settings=t.plan(t.STAGE_3B))
    t.atomic(home / "report.json", report)
    result = compare.compare(home, away, 100)
    gaps = result["R_cell_tinyzero_minus_reasoning_gym"][-1]
    assert gaps["H"]["pp"] == 20 and gaps["A"]["pp"] == -20
    assert gaps["H_minus_A"]["ci90_pp"] is None
    frame.to_csv(home / "scores.csv", index=False)
    result = compare.compare(home, away, 100)
    gaps = result["R_cell_tinyzero_minus_reasoning_gym"][-1]
    assert gaps["H_minus_A"]["pp"] == 40 and gaps["half_interaction"]["pp"] == 20
    assert gaps["H_minus_A"]["ci90_pp"][0] > 0
    assert result["gain_vs_C"][0]["A"]["ci90_pp"] == [0, 0]
    frame.iloc[[0, 10], frame.columns.get_loc("correct")] = [0, 1]
    frame.to_csv(home / "scores.csv", index=False)
    with pytest.raises(ValueError, match="outcomes differ"):
        compare.compare(home, away, 100)
