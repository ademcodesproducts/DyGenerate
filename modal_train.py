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
    "exp3/positive3b.json",
    "exp3/positive3bA.json",
    "exp3/away.jsonl",
    "requirements-train.txt",
    "requirements-modal.txt",
}
TRACKED = modal_sync.tracked_files(config.ROOT) if modal.is_local() else set()
# Upper planning rate with overhead. One clock includes setup, retries and both evaluations.
RATE = 2.60
RESERVE = {"C": 1200, "train": 900, "H": 0, "A": 0}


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
    reserve = RESERVE[action]
    if action == "train" and stage in pilot.POSITIVES:
        reserve = round(
            pilot.MARGIN
            * pilot.plan(stage).get("evaluation_seconds", pilot.FINAL_SECONDS)
        )
    if not math.isfinite(left) or left > budget(stage) + 5 or left <= reserve + 60:
        raise TimeoutError("insufficient or invalid remaining stage budget")
    return math.floor(left - reserve)


def require_active(stage):
    if stage != pilot.STAGE_A:
        raise ValueError(
            "only positive3bA is active; prior stages closed and diluted awaits replanning"
        )


def preflight(stage, approval, audit, tracked):
    require_active(stage)
    p = pilot.plan(stage)
    if approval != f"{stage}-{p['cap_usd']}USD":
        raise ValueError("explicit stage and cap acknowledgment required")
    if FILES - tracked or any((config.ROOT / name).is_symlink() for name in FILES):
        raise ValueError("only tracked, regular inputs permitted")
    pilot.training_pool(stage)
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
    skipped = action == "train" and status.exists() and progress["step"] == 0
    fallback = (
        "inconclusive (budget)"
        if reason == "timeout"
        else "inconclusive (incomplete evaluation)"
    )
    parent_gate = root / "parent_gate.json"
    gate = json.loads(parent_gate.read_text()) if parent_gate.exists() else None
    if action == "C" and gate and not gate["passed"]:
        fallback = "hold (parent below 5% at both sizes)"
    pilot.atomic(
        root / "report.json",
        {
            "numeric_pass": False,
            "parent_gate": gate,
            "completed_updates": progress["step"],
            "evaluation_complete": False,
            "action": action,
            "reason": reason,
            "verdict": pilot.stop_verdict(progress, fallback),
            "training": progress,
            "phase_seconds": pilot.phase_seconds(root, progress),
            "evaluation_skipped": skipped,
            "interpretation": "Zero updates. Trained-model evaluation skipped because the policy is still the parent."
            if skipped
            else "Incomplete run. This tests only these settings.",
            "manual_audit": json.loads(audit.read_text()) if audit.exists() else [],
        },
    )


def saved_primary(root, reason):
    """Keep the audited primary checkpoint on timeout, error or restart."""
    path = root / "report.json"
    if not path.exists():
        return None
    result = json.loads(path.read_text())
    if not result.get("evaluation_complete"):
        return None
    result["phase_seconds"].update(pilot.phase_seconds(root, result["training"]))
    if result.get("secondary_status") == "pending":
        result["secondary_status"] = reason
    pilot.atomic(path, result)
    return result


def worker(stage, action, deadline, commit):
    require_active(stage)
    if action not in ("train", "A"):
        raise ValueError("only train and A are allowed")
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
    pilot.atomic(manifest, info)
    volume.commit()
    marker = root / f"{action}.done"
    if action == "A" and not marker.exists():
        saved = saved_primary(root, "interrupted")
        if saved:
            pilot.atomic(marker, info)
            volume.commit()
            return saved
    if not marker.exists():
        incomplete_report(root, action, "pending")
        volume.commit()
        now = time.time()
        seconds = remaining(stage, action, deadline, now)
        stop = now + seconds
        cmd = [sys.executable, "train_grpo.py", stage, action, str(root), str(stop)]
        start = time.monotonic()
        code = modal_sync.run_with_commits(cmd, ROOT, volume.commit, 60, stop)
        elapsed = time.monotonic() - start
        times = pilot.phase_seconds(root)
        times[action] = times.get(action, 0) + elapsed
        pilot.atomic(root / "phase_seconds.json", times)
        if action == "A" and saved_primary(
            root, "timeout" if code is None else f"exit {code}"
        ):
            # A deadline during the optional check closes the stage normally.
            # Surface unexpected child errors even when the primary survived.
            if code is None:
                code = 0
        else:
            reason = (
                "timeout" if code is None else (f"exit {code}" if code else "pending")
            )
            if action == "A" and code == 0:
                raise RuntimeError("missing primary report")
            if action == "train" and code == 0:
                trained = json.loads((root / "trained.json").read_text())
                if trained["step"] == 0:
                    reason = trained["stop_reason"]
            incomplete_report(root, action, reason)
        volume.commit()
        cache.commit()
        if code != 0:
            raise RuntimeError(f"{action} failed or timed out ({code})")
        pilot.atomic(marker, info)
        volume.commit()
    if action == "A":
        return json.loads((root / "report.json").read_text())
    if action == "train":
        result = json.loads((root / "report.json").read_text())
        if result.get("evaluation_skipped"):
            return result
    return None


@app.function(image=image(True), **OPTIONS)
def fit(stage: str, deadline: float, commit: str):
    return worker(stage, "train", deadline, commit)


@app.function(image=image(False), **OPTIONS)
def evaluate(stage: str, action: str, deadline: float, commit: str):
    if action != "A":
        raise ValueError("invalid evaluation target")
    return worker(stage, action, deadline, commit)


@app.local_entrypoint()
def main(stage: str, approval: str, audit: str = "", resume: bool = False):
    started = time.time()
    commit = preflight(stage, approval, audit, TRACKED)
    require_active(stage)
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
        if ledger.get(stage + "-done-A", False):
            raise RuntimeError("stage already complete")
        for action in ("train", "A"):
            marker = stage + "-done-" + action
            if ledger.get(marker, False):
                continue
            timeout = remaining(stage, action, deadline, time.time()) + 30
            if action == "train":
                result = fit.with_options(timeout=timeout).remote(
                    stage, deadline, commit
                )
                if result is not None:
                    # A terminal zero-step report must also close the stage on resume.
                    ledger.put(stage + "-pass", False)
                    ledger.put(stage + "-done-A", True)
                    ledger.put(marker, True)
                    print(json.dumps(result, indent=2))
                    return
            else:
                result = evaluate.with_options(timeout=timeout).remote(
                    stage, action, deadline, commit
                )
            if action != "A":
                ledger.put(marker, True)
        print(json.dumps(result, indent=2))
        ledger.put(stage + "-pass", bool(result["numeric_pass"]))
        ledger.put(marker, True)
    finally:
        ledger.pop(lock)
