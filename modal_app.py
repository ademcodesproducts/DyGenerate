"""Runs run_vllm.py for one model on a Modal L40S and brings the responses back to HARNESS_SHARED/responses/.

    modal run modal_app.py --model qwen2.5-7b-instruct \\
        --items items/futoshiki_synlogic_eval_smoke.jsonl,items/futoshiki_reasoning_gym_eval_smoke.jsonl \\
        --limit 5

Every `modal run` of this file rents a GPU and costs money: the human approves each one (CLAUDE.md).
Run it from Windows in the worktree whose items you want, with HARNESS_SHARED set and the modal client
installed (see docs/setup_modal.md).

How the responses travel (CONTRACTS.md section 2 layout, so score.py needs no change):
1. Before the run: remote lines that are not local yet (left by a run that crashed) are merged into the local
   files, then the local files this run appends to are uploaded. The remote run resumes from the local state.
2. In the container: run_vllm.py --machine modal_l40s writes responses/<model>/ on the Volume
   `dygenerate-responses`, which is committed every two minutes, so a crash loses at most a few batches.
3. After the run, failed or not: remote lines that are not local yet are appended to the local files.
Model weights are cached on the Volume `dygenerate-hf-cache`, so only a model's first run downloads it.
"""

from pathlib import Path, PurePosixPath

import modal

import config
import modal_sync

VLLM_VERSION = "0.34.0"  # must match requirements-modal.txt
GPU = "L40S"
MACHINE = "modal_l40s"  # config.MACHINES profile
TIMEOUT_HOURS = 8  # a longer run stops here; rerun the same command and it resumes
COMMIT_EVERY_SECONDS = 120

REMOTE_ROOT = "/root/harness"
REMOTE_SHARED = "/shared"
REMOTE_RESPONSES = f"{REMOTE_SHARED}/responses"
HF_HOME = "/root/.cache/huggingface"

image = (
    modal.Image.debian_slim(python_version="3.11")
    # vLLM compiles kernels at startup (torch inductor, Triton), which needs a C compiler; slim images have none.
    .apt_install("build-essential")
    .uv_pip_install(requirements=[str(config.ROOT / "requirements-modal.txt")])
    .env({"HF_HOME": HF_HOME, "HARNESS_SHARED": REMOTE_SHARED, "PYTHONPATH": REMOTE_ROOT})
    .add_local_dir(
        config.ROOT,
        REMOTE_ROOT,
        ignore=[
            ".git",
            ".venv",
            ".claude",
            "**/__pycache__",
            "**/.pytest_cache",
            "responses",
            "results",
            "external",
        ],
    )
)

app = modal.App("dygenerate-harness")
hf_cache = modal.Volume.from_name("dygenerate-hf-cache", create_if_missing=True)
responses = modal.Volume.from_name("dygenerate-responses", create_if_missing=True)


@app.function(
    image=image,
    gpu=GPU,
    volumes={HF_HOME: hf_cache, REMOTE_RESPONSES: responses},
    timeout=TIMEOUT_HOURS * 3600,
)
def run_remote(argv: list[str]) -> int:
    import sys

    def commit():
        responses.commit()

    code = modal_sync.run_with_commits(
        [sys.executable, "run_vllm.py", *argv], REMOTE_ROOT, commit, COMMIT_EVERY_SECONDS
    )
    hf_cache.commit()
    return code


def output_names(item_files, prompt_versions):
    return [f"{Path(f).stem}_{p}.jsonl" for f in item_files for p in prompt_versions]


def item_paths(spec):
    """Comma-separated item files, which must be in this checkout's items/ folder (the one the image ships)."""
    paths = []
    for part in spec.split(","):
        path = Path(part.strip()).resolve()
        if path.parent != config.ITEMS_DIR.resolve() or not path.is_file():
            raise SystemExit(f"{part}: not an item file in {config.ITEMS_DIR}")
        paths.append(path)
    return paths


def remote_names(model):
    try:
        entries = responses.listdir(f"/{model}")
    except (modal.exception.NotFoundError, FileNotFoundError):
        return []
    return [PurePosixPath(e.path).name for e in entries if e.type == modal.volume.FileEntryType.FILE]


def pull(model):
    """Append to the local files every remote line they do not have yet."""
    local_dir = config.RESPONSES_DIR / model
    for name in remote_names(model):
        data = b"".join(responses.read_file(f"/{model}/{name}"))
        stats = modal_sync.merge_into(local_dir / name, data)
        print(f"pull {model}/{name}: {stats}")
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


@app.local_entrypoint()
def main(
    model: str,
    items: str,
    prompts: str = "native,canonical",
    limit: int = 0,
    samples: int = 0,
    batch_size: int = 64,
):
    import run_vllm  # imports no vllm at module level

    if model not in config.MODELS:
        raise SystemExit(f"unknown model {model}; choose from {list(config.MODELS)}")
    run_vllm.model_config(model, MACHINE)  # fails here, before any GPU time, if the model does not fit
    prompt_versions = [p.strip() for p in prompts.split(",")]
    for p in prompt_versions:
        if p not in config.PROMPT_VERSIONS:
            raise SystemExit(f"unknown prompt version {p}")
    paths = item_paths(items)

    argv = ["--model", model, "--machine", MACHINE, "--batch-size", str(batch_size)]
    argv += ["--items", *[f"items/{p.name}" for p in paths], "--prompt", *prompt_versions]
    if limit:
        argv += ["--limit", str(limit)]
    if samples:
        argv += ["--samples", str(samples)]

    pull(model)
    push(model, output_names(paths, prompt_versions))
    print("run_vllm.py " + " ".join(argv))
    try:
        code = run_remote.remote(argv)
    finally:
        pull(model)
    if code:
        raise SystemExit(f"run_vllm.py exited with code {code}; rerun the same command to resume")
