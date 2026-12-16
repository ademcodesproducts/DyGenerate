"""Runs run_vllm.py for one model on a Modal L40S and brings the responses back to HARNESS_SHARED/responses/.

    python -m modal run modal_app.py --model qwen2.5-7b-instruct \\
        --items items/futoshiki_synlogic_eval_smoke.jsonl,items/futoshiki_reasoning_gym_eval_smoke.jsonl \\
        --limit 5

Every `modal run` of this file rents a GPU and costs money: the human approves each one.
Run it from the root of a git checkout, with HARNESS_SHARED set (docs/setup_modal.md). Only files git tracks
are uploaded.

How the responses travel (CONTRACTS.md section 2 layout, so score.py needs no change):
1. Local checks, before any GPU time: model, prompt versions, item files (tracked by git), and every response
   file the run will extend must parse as JSONL.
2. Pull: remote lines that are not local yet (left by a run that crashed) are merged into the local files.
   With --fresh, the remote copies of this run's files are deleted instead, and local copies must not exist.
3. Push: the local files this run appends to are uploaded, so the remote run resumes from the local state.
4. In the container: run_vllm.py --machine modal_l40s writes responses/<model>/ on the Volume
   `dygenerate-responses`, committed every two minutes. The run stops when its time budget is used up.
5. Pull again, failed run or not.
Model weights are cached on the Volume `dygenerate-hf-cache`, so only a model's first run downloads it.
"""

import os
from pathlib import Path, PurePosixPath

import modal

import config
import modal_sync

VLLM_VERSION = "0.34.0"  # must match requirements-modal.txt
GPU = "L40S"
MACHINE = "modal_l40s"  # config.MACHINES profile
DEFAULT_TIMEOUT_HOURS = 1.0  # per command; --timeout-hours for long runs (at most 24, Modal's limit)
MAX_TIMEOUT_HOURS = 24.0
COMMIT_EVERY_SECONDS = 120

REMOTE_ROOT = "/root/harness"
REMOTE_SHARED = "/shared"
REMOTE_RESPONSES = f"{REMOTE_SHARED}/responses"
DEADLINES = ".deadlines"  # folder on the responses Volume: one file per function call
HF_HOME = "/root/.cache/huggingface"

# vLLM settings for every model run in the image; run_vllm.py records them in run_log.jsonl.
# VLLM_USE_FLASHINFER_SAMPLER=0: vLLM's start-up warm-up would JIT-compile FlashInfer's sampler with the pip nvcc
# (13.5), which CCCL rejects against the CUDA 13.0 runtime headers, so the engine never starts. Sampling is
# unchanged: vLLM 0.34 uses the fused FlashInfer sampler only for batches with no per-request seed, and
# run_vllm.py seeds every request, so real batches always take the PyTorch top-k/top-p + seeded Gumbel path.
VLLM_ENV = {"VLLM_USE_FLASHINFER_SAMPLER": "0"}

# Only files git tracks are uploaded: never untracked notes (CLAUDE.local.md, idea.txt) or data.
# git works on Windows here, not in WSL; the list is made where `modal run` is typed. In the container this
# module is imported again but nothing is uploaded, so the list is not needed there.
TRACKED = modal_sync.tracked_files(config.ROOT) if modal.is_local() else set()

image = (
    modal.Image.debian_slim(python_version="3.11")
    # vLLM compiles kernels at startup (torch inductor and Triton in C, FlashInfer in C++): it needs gcc and g++.
    .apt_install("build-essential")
    .uv_pip_install(requirements=[str(config.ROOT / "requirements-modal.txt")])
    .env({"HF_HOME": HF_HOME, "HARNESS_SHARED": REMOTE_SHARED, "PYTHONPATH": REMOTE_ROOT, **VLLM_ENV})
    .add_local_dir(config.ROOT, REMOTE_ROOT, ignore=modal_sync.untracked_filter(config.ROOT, TRACKED))
)

app = modal.App("dygenerate-harness")
hf_cache = modal.Volume.from_name("dygenerate-hf-cache", create_if_missing=True)
responses = modal.Volume.from_name("dygenerate-responses", create_if_missing=True)


@app.function(
    image=image,
    gpu=GPU,
    volumes={HF_HOME: hf_cache, REMOTE_RESPONSES: responses},
    timeout=int(DEFAULT_TIMEOUT_HOURS * 3600),  # replaced per run by main() through with_options
    retries=0,  # a failure is not retried; rerun the command to resume
)
def run_remote(argv: list[str], budget_seconds: int) -> int | None:
    """Run run_vllm.py; None if the time budget ran out.

    Modal restarts a preempted run on the same input, possibly with a fresh timeout (its docs do not say). The
    deadline is kept on the Volume under the function call id, so a restart keeps the first attempt's deadline.
    """
    import sys

    call_id = modal.current_function_call_id() or "unknown"
    deadline, created = modal_sync.deadline_for(f"{REMOTE_RESPONSES}/{DEADLINES}/{call_id}", budget_seconds)
    if created:
        responses.commit()
    else:
        print("Restarted attempt (preemption?): keeping the first attempt's deadline.")
    code = modal_sync.run_with_commits(
        [sys.executable, "run_vllm.py", *argv], REMOTE_ROOT, responses.commit, COMMIT_EVERY_SECONDS, deadline
    )
    hf_cache.commit()
    return code


def output_names(item_files, prompt_versions):
    return [f"{Path(f).stem}_{p}.jsonl" for f in item_files for p in prompt_versions]


def item_paths(spec, tracked=None):
    """Comma-separated item files: in this checkout's items/ folder and tracked by git (only those ship)."""
    tracked = TRACKED if tracked is None else tracked
    paths = []
    for part in spec.split(","):
        path = Path(part.strip()).resolve()
        if path.parent != config.ITEMS_DIR.resolve() or not path.is_file():
            raise SystemExit(f"{part}: not an item file in {config.ITEMS_DIR}")
        if f"items/{path.name}" not in tracked:
            raise SystemExit(f"{part}: not tracked by git, so it would not be uploaded; commit it first")
        paths.append(path)
    return paths


def check_local_files(model, names):
    """Fail before any GPU time if a response file this run extends cannot be appended to safely."""
    bad = {}
    for name in names:
        path = config.RESPONSES_DIR / model / name
        if path.is_file():
            problems = modal_sync.jsonl_problems(path)
            if problems:
                bad[path] = problems
    if bad:
        lines = [f"  {path}: {'; '.join(p)}" for path, p in bad.items()]
        raise SystemExit(
            "These response files are damaged (a run was killed mid-write?). Fix or move them, then rerun:\n"
            + "\n".join(lines)
        )


def remote_names(model):
    try:
        entries = responses.listdir(f"/{model}")
    except (modal.exception.NotFoundError, FileNotFoundError):
        return []
    return [PurePosixPath(e.path).name for e in entries if e.type == modal.volume.FileEntryType.FILE]


def pull(model, skip=()):
    """Append to the local files every remote line they do not have yet."""
    local_dir = config.RESPONSES_DIR / model
    for name in remote_names(model):
        if name in skip:
            continue
        local = local_dir / name
        existed = local.exists()
        data = b"".join(responses.read_file(f"/{model}/{name}"))
        stats = modal_sync.merge_into(local, data)
        print(f"pull {model}/{name}: {stats}")
        if not existed and stats["added"] and name != modal_sync.RUN_LOG:
            print(
                f"NOTE: {name} was not here locally; {stats['added']} records were restored from Modal. "
                "To redo the file instead, delete it locally and rerun with --fresh."
            )
        if stats["conflicts"]:
            print(f"WARNING: {stats['conflicts']} remote records in {name} differ from local ones and were not added")


def push(model, names):
    """Upload the local files a run appends to, replacing the remote copies."""
    local_dir = config.RESPONSES_DIR / model
    present = [n for n in names if (local_dir / n).is_file()]
    if not present:
        return
    with responses.batch_upload(force=True) as batch:
        for name in present:
            batch.put_file(local_dir / name, f"/{model}/{name}")
    print(f"push {model}: {present}")


def start_fresh(model, names):
    """--fresh: this run's files start empty. Local copies must be gone already; remote copies are deleted."""
    present = [config.RESPONSES_DIR / model / n for n in names if (config.RESPONSES_DIR / model / n).exists()]
    if present:
        raise SystemExit(
            "--fresh needs these local files gone first (delete or move them yourself):\n"
            + "\n".join(f"  {p}" for p in present)
        )
    remote = set(remote_names(model))
    for name in names:
        if name in remote:
            responses.remove_file(f"/{model}/{name}")
            print(f"fresh: deleted {model}/{name} on the Volume")


@app.local_entrypoint()
def main(
    model: str,
    items: str,
    prompts: str = "native,canonical",
    limit: int = 0,
    samples: int = 0,
    batch_size: int = 64,
    timeout_hours: float = DEFAULT_TIMEOUT_HOURS,
    fresh: bool = False,
):
    import run_vllm  # imports no vllm at module level

    if "HARNESS_SHARED" not in os.environ:
        raise SystemExit("HARNESS_SHARED is not set: pulled responses would land in this checkout, not the shared folder")
    if model not in config.MODELS:
        raise SystemExit(f"unknown model {model}; choose from {list(config.MODELS)}")
    run_vllm.model_config(model, MACHINE)  # fails here, before any GPU time, if the model does not fit
    if not 0 < timeout_hours <= MAX_TIMEOUT_HOURS:
        raise SystemExit(f"--timeout-hours must be in (0, {MAX_TIMEOUT_HOURS}]")
    prompt_versions = [p.strip() for p in prompts.split(",")]
    try:  # before any GPU time: unknown versions, and "training" for a model without the flag
        run_vllm.check_prompt_versions(model, config.MODELS[model], prompt_versions)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    paths = item_paths(items)
    names = output_names(paths, prompt_versions)
    check_local_files(model, names)

    argv = ["--model", model, "--machine", MACHINE, "--batch-size", str(batch_size)]
    argv += ["--items", *[f"items/{p.name}" for p in paths], "--prompt", *prompt_versions]
    if limit:
        argv += ["--limit", str(limit)]
    if samples:
        argv += ["--samples", str(samples)]

    if fresh:
        start_fresh(model, names)
    pull(model, skip=names if fresh else ())
    push(model, names)
    budget = int(timeout_hours * 3600)
    print(f"run_vllm.py {' '.join(argv)}  (time budget {timeout_hours} h)")
    try:
        # Modal's timeout is a backstop a little above the budget, which run_remote enforces itself.
        code = run_remote.with_options(timeout=min(budget + 600, int(MAX_TIMEOUT_HOURS * 3600))).remote(
            argv, budget
        )
    finally:
        pull(model)
    if code is None:
        raise SystemExit(f"time budget of {timeout_hours} h used up; rerun the same command to resume")
    if code:
        raise SystemExit(f"run_vllm.py exited with code {code}; rerun the same command to resume")
