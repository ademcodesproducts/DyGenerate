"""Offline checks for the proposed registry and the unapproved CALIB-0 jobs."""

import ast
import hashlib
import json
import re

import config
import items
import plan_runs


def test_calibration_manifest(monkeypatch):
    patch = (config.ROOT / "docs/calib_models.patch").read_text(encoding="utf8")
    additions = [
        line[1:]
        for line in patch.splitlines()
        if line.startswith("+") and not line.startswith("+++")
    ]
    models = ast.literal_eval(
        "{"
        + "\n".join(line for line in additions if line.strip() != "**MODAL_L40S,")
        + "}"
    )
    assert len(models) == 16
    assert len({(m["hf_id"], m["revision"]) for m in models.values()}) == 8
    for name, model in models.items():
        assert re.fullmatch("[a-f0-9]{40}", model["revision"])
        assert model["format"] == "chat" and model["role"] == "calibration"
        monkeypatch.setitem(config.MODELS, name, {**model, **config.MODAL_L40S})
    manifest = plan_runs.load_manifest(config.ROOT / "runs.toml")
    assert len(manifest["runs"]) == 32
    costs = {"screen": 0.0, "priority": 0.0}
    for run in manifest["runs"]:
        assert (
            not run["approved"]
            and run["samples"] == 1
            and run["prompts"] == ["canonical"]
        )
        assert not run["limit"]
        model = run["model"]
        task = models[model]["task"]
        screen = run["id"].startswith("s1-")
        splits = ["screen"] if screen else ["fit", "validation"]
        assert set(run["items"]) == {
            f"items/{task}_{g}_calib_{s}.jsonl"
            for g in config.TASKS[task]["generators"]
            for s in splits
        }
        n = 80 if task == "countdown" else 160
        assert sum(plan_runs.expected_records(run).values()) == (
            n if screen else 2400 - n
        )
        cost = (run["cap_hours"] + plan_runs.BACKSTOP_HOURS) * manifest[
            "price_per_hour"
        ]
        if screen:
            costs["screen"] += cost
        if task == "countdown" or (screen and model in ("cal-fu-q7", "cal-fu-r7")):
            costs["priority"] += cost
    assert max(costs.values()) <= 25


def test_calibration_integrity():
    hashes = set()
    seeds = set()
    for path in config.ITEMS_DIR.glob("*_calib_*.jsonl"):
        side = json.loads(path.with_suffix(".summary.json").read_text())
        assert side["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        rows = items.read_jsonl(path)
        assert side["items"] == len(rows)
        for it in rows:
            assert it["purpose"] == "calib"
            h = items.canonical_hash(it["task"], it["puzzle"])
            assert h not in hashes and it["seed"] not in seeds
            hashes.add(h)
            seeds.add(it["seed"])
    assert len(hashes) == 4800
    for path in config.ITEMS_DIR.glob("*_eval_*.jsonl"):
        for it in items.read_jsonl(path):
            assert items.canonical_hash(it["task"], it["puzzle"]) not in hashes
