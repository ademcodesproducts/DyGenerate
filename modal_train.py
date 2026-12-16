"""Budgeted EXP3 feasibility stages. Importing the module does not submit work."""

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import modal

import config
import modal_sync
import train_grpo as pilot

ROOT = "/root/harness"
WORK = "/exp3"
CACHE = "/root/.cache/huggingface"
FILES = {
    "config.py",
    "items.py",
    "parse.py",
    "verify.py",
    "score.py",
    "prompts.py",
    "modal_sync.py",
    "run_vllm.py",
    "train_grpo.py",
    "modal_train.py",
    "exp3/pilot.jsonl",
    "exp3/positive.json",
    "exp3/diluted.json",
    "requirements-train.txt",
    "requirements-modal.txt",
}
TRACKED = modal_sync.tracked_files(config.ROOT) if modal.is_local() else set()
# Upper planning rate with overhead. One clock includes setup, retries and both evaluations.
RATE = 2.60
RESERVE = {"C": 1200, "train": 900, "H": 0}


def image(training):
    requirements = "requirements-train.txt" if training else "requirements-modal.txt"
    base = modal.Image.debian_slim(python_version="3.11").apt_install("build-essential")
    base = base.uv_pip_install(requirements=[str(config.ROOT / requirements)])
    if not training:
        base = base.uv_pip_install("pandas==2.3.3")
    return base.env(
        {
            "HF_HOME": CACHE,
            "PYTHONPATH": ROOT,
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "HF_HUB_DISABLE_TELEMETRY": "1",
        }
    ).add_local_dir(
        config.ROOT,
        ROOT,
        ignore=modal_sync.untracked_filter(config.ROOT, FILES & TRACKED),
    )


app = modal.App("dygenerate-exp3")
volume = modal.Volume.from_name("dygenerate-exp3-pilot", create_if_missing=True)
cache = modal.Volume.from_name("dygenerate-hf-cache", create_if_missing=True)
ledger = modal.Dict.from_name("dygenerate-exp3-budgets", create_if_missing=True)
OPTIONS = {
    "gpu": "L40S",
    "volumes": {WORK: volume, CACHE: cache},
    "retries": 0,
    "scaledown_window": 2,
    "max_containers": 1,
    "timeout": 10800,
}


def budget(stage):
    return math.floor(pilot.plan(stage)["cap_usd"] * 3600 / RATE) - 180


def remaining(stage, action, deadline, now):
    left = deadline - now
    reserve = (
        pilot.FINAL_RESERVE
        if stage == "positive" and action == "train"
        else RESERVE[action]
    )
    if not math.isfinite(left) or left > budget(stage) + 5 or left <= reserve + 60:
        raise TimeoutError("insufficient or invalid remaining stage budget")
    return math.floor(left - reserve)


def preflight(stage, approval, audit, tracked):
    p = pilot.plan(stage)
    if approval != f"{stage}-{p['cap_usd']}USD":
        raise ValueError("explicit stage and cap acknowledgment required")
    if stage == "diluted" and audit != "positive-reviewed-100of100":
        raise ValueError("stage 1 reward audit and review required")
    if FILES - tracked or any((config.ROOT / name).is_symlink() for name in FILES):
        raise ValueError("only tracked, regular inputs permitted")
    pilot.load_pool()
    subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", *sorted(FILES)],
        cwd=config.ROOT,
        check=True,
    )
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=config.ROOT, text=True
    ).strip()


def incomplete_report(root, action, reason):
    """Leave a fail-closed report even if a child is killed before scoring."""
    status = root / "trained.json"
    if status.exists():
        progress = json.loads(status.read_text())
    else:
        steps = sorted(root.glob("step-*.json"))
        progress = (
            json.loads(steps[-1].read_text())["progress"] if steps else {"step": 0}
        )
    audit = root / "manual_audit.json"
    pilot.atomic(
        root / "report.json",
        {
            "numeric_pass": False,
            "completed_updates": progress["step"],
            "evaluation_complete": False,
            "action": action,
            "reason": reason,
            "verdict": "inconclusive (budget)"
            if progress["step"] < 100
            else "inconclusive (incomplete evaluation)",
            "interpretation": "Incomplete run. This tests only these settings.",
            "manual_audit": json.loads(audit.read_text()) if audit.exists() else [],
        },
    )


def worker(stage, action, deadline, commit):
    volume.reload()
    cache.reload()
    root = Path(WORK) / stage
    root.mkdir(exist_ok=True)
    info = {
        "stage": stage,
        "deadline": deadline,
        "commit": commit,
        "plan": pilot.plan(stage),
    }
    manifest = root / "run.json"
    if manifest.exists() and json.loads(manifest.read_text()) != info:
        raise RuntimeError("refusing changed run identity or deadline")
    if (
        stage == "diluted"
        and not json.loads((Path(WORK) / "positive" / "report.json").read_text())[
            "numeric_pass"
        ]
    ):
        raise RuntimeError("stage 1 did not pass")
    pilot.atomic(manifest, info)
    volume.commit()
    marker = root / f"{action}.done"
    if not marker.exists():
        if stage == "positive":
            incomplete_report(root, action, "pending")
            volume.commit()
        now = time.time()
        seconds = remaining(stage, action, deadline, now)
        stop = now + seconds
        cmd = [sys.executable, "train_grpo.py", stage, action, str(root), str(stop)]
        code = modal_sync.run_with_commits(cmd, ROOT, volume.commit, 60, stop)
        if stage == "positive" and (code != 0 or action != "H"):
            reason = (
                "timeout" if code is None else (f"exit {code}" if code else "pending")
            )
            incomplete_report(root, action, reason)
        volume.commit()
        cache.commit()
        if code != 0:
            raise RuntimeError(f"{action} failed or timed out ({code})")
        pilot.atomic(marker, info)
        volume.commit()
    if action == "H":
        return json.loads((root / "report.json").read_text())


@app.function(image=image(True), **OPTIONS)
def fit(stage: str, deadline: float, commit: str):
    worker(stage, "train", deadline, commit)


@app.function(image=image(False), **OPTIONS)
def evaluate(stage: str, action: str, deadline: float, commit: str):
    if action not in ("C", "H"):
        raise ValueError("invalid evaluation target")
    return worker(stage, action, deadline, commit)


@app.local_entrypoint()
def main(stage: str, approval: str, audit: str = "", resume: bool = False):
    started = time.time()
    commit = preflight(stage, approval, audit, TRACKED)
    if stage == "diluted" and not ledger.get("positive-pass", False):
        raise RuntimeError("no passing stage 1")
    lock = stage + "-active"
    if not ledger.put(lock, True, skip_if_exists=True):
        raise RuntimeError(
            "already active or interrupted, verify termination before releasing lock"
        )
    try:
        key = stage + "-clock"
        if not resume and not ledger.put(
            key, (commit, started + budget(stage)), skip_if_exists=True
        ):
            raise RuntimeError("clock exists, no fresh budget")
        old_commit, deadline = ledger[key]
        if commit != old_commit:
            raise RuntimeError("resume requires the original commit")
        for action in ("C", "train", "H"):
            marker = stage + "-done-" + action
            if ledger.get(marker, False):
                if action == "H":
                    raise RuntimeError("stage already complete")
                continue
            timeout = remaining(stage, action, deadline, time.time()) + 30
            if action == "train":
                fit.with_options(timeout=timeout).remote(stage, deadline, commit)
            else:
                result = evaluate.with_options(timeout=timeout).remote(
                    stage, action, deadline, commit
                )
            if action != "H":
                ledger.put(marker, True)
        print(json.dumps(result, indent=2))
        ledger.put(stage + "-pass", bool(result["numeric_pass"]))
        ledger.put(marker, True)
    finally:
        ledger.pop(lock)
