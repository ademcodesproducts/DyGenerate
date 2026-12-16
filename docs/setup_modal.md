# Modal setup (L40S runs of run_vllm.py)

`modal_app.py` runs `run_vllm.py` for one model on a Modal L40S (48 GB) and brings the responses back to
`HARNESS_SHARED/responses/<model>/` in the layout of docs/CONTRACTS.md section 2. Every `modal run` rents a GPU
and costs money.

## 1. Client (where you type `modal run`)

- Python with `modal` installed (client 1.7.0 was used) and a token in `~/.modal.toml` (`modal token new`).
- `HARNESS_SHARED` set to the shared data folder, so pulled responses land where `score.py` reads them. The
  run refuses to start without it.
- Run from the root of a git checkout, where git works (on Windows here; not in WSL, see setup_wsl.md). Only
  files git tracks are uploaded: code, `requirements-modal.txt` and `items/`. Untracked files (notes such as
  `CLAUDE.local.md` or `idea.txt`, data, venvs) never leave the machine. Uncommitted edits to tracked files do
  ship, and new item files must be committed before they can be run.
- Use `python -m modal ...`. A venv that was moved keeps console-script launchers (`modal.exe`) that point at
  its old path and fail without a message.

## 2. What runs where

| Step | Where | Notes |
|---|---|---|
| checks | local | model fits the `modal_l40s` profile; prompt versions; item files are in `items/` and tracked; every response file the run extends parses as JSONL and ends with a newline. Any failure stops here, before GPU time. |
| `--fresh` (optional) | local, Volume | see "Redoing a file" |
| pull, then push | local ↔ Volume `dygenerate-responses` | merges lines left by a crashed run, then uploads the local files this run appends to |
| `run_vllm.py --machine modal_l40s` | L40S container | image: Debian slim, Python 3.11, build-essential, `requirements-modal.txt` (vllm 0.34.0) |
| commits | container | the responses Volume is committed every 2 minutes and at the end |
| pull | local | after the run, failed or not: appends remote lines that are not local yet |

- Weights are cached on the Volume `dygenerate-hf-cache` (`HF_HOME`); only a model's first run downloads it.
- The profile `config.MACHINES["modal_l40s"]`: bf16, tensor parallel 1, memory share 0.9. Each model keeps its
  own `max_model_len` and `max_new_tokens`, so token budgets match runs on other machines; the profile only
  refuses a model whose `max_model_len` is over 32,768.
- Resuming: rerun the same command. `run_vllm.py` skips items that have all their samples, and the pull never
  adds a second record for the same (item, prompt version, sample).
- No Hugging Face token is passed. Only `llama3.2-3b-instruct` is gated; running it here would need a token as
  a Modal secret, which is not set up.

### One machine for everything

Decision (2026-12-14): every model runs on Modal L40S (bf16); the RTX 4060 and Kaggle profiles stay in the code
but are not used for results. The reason: the `modal_l40s` profile runs in bf16, the Kaggle and RTX 4060
profiles in fp16. If a model's home file ran on one
machine and its away file on another, the precision difference would fall exactly on home vs away. Every
response record carries `machine` and `dtype` (CONTRACTS.md section 2), so this can be checked. Do not finish a
file on Modal that was started elsewhere: push would upload the partial file and Modal would complete it.

### Cost cap and preemption

- Each command has a time budget, `--timeout-hours`, default 1 (at most 24, Modal's limit). Past it the run is
  stopped; what was written is kept and the command exits with "time budget used up". Rerun to resume. Use a
  larger budget for long runs.
- `retries=0`: a run that fails is not retried by Modal.
- Modal's timeout is per execution attempt ([timeouts](https://modal.com/docs/guide/timeouts)). GPU functions
  are preemptible, and a preempted function is restarted "on the same input"
  ([preemption](https://modal.com/docs/guide/preemption)); the `nonpreemptible` option is not supported for GPU
  functions. The docs do not say whether that restart gets a fresh timeout, or how many restarts can happen. So
  the budget is enforced inside the container as well: the first attempt writes its deadline to the responses
  Volume under the function call id (`/.deadlines/<id>`), and a restarted attempt keeps that deadline. Modal's
  own timeout is set 10 minutes above the budget as a backstop. This assumes a restart keeps the function call
  id, which "the same input" suggests but the docs do not state.
- Worst case per command, if that assumption holds: budget + 10 minutes of L40S time (1 h budget: about $2.50).

### Redoing a file

Deleting a local response file is not enough: the next pull would copy the old records back from the Volume
(the run prints a NOTE when it restores a file that was missing locally). To redo files:

1. Delete or move the local copies yourself.
2. Rerun the same command with `--fresh`. It refuses to start while a local copy of one of this run's files
   exists, deletes the remote copies of exactly this run's files, and skips them in the first pull.

By hand, without a run: `python -m modal volume rm dygenerate-responses /<model>/<file>.jsonl`, and
`python -m modal volume ls dygenerate-responses /<model>` to list what is there.

## 3. Smoke run

```
python -m modal run modal_app.py --model qwen2.5-7b-instruct \
    --items items/futoshiki_synlogic_eval_smoke.jsonl,items/futoshiki_reasoning_gym_eval_smoke.jsonl \
    --limit 5
```

5 items from each of the two Futoshiki smoke files, both prompt versions (the default `--prompts
native,canonical`), 1 sample each: 20 responses in `responses/qwen2.5-7b-instruct/`. Time budget: the default
1 hour. The first 5 items of each file are all 4x4, so this says little about timing on larger puzzles.

## 3b. Launching runs from a manifest (plan_runs.py)

For more than one run, use `plan_runs.py` instead of typing `modal run`. It reads `HARNESS_SHARED/runs.toml`
(format: `docs/runs.example.toml`; every run starts with `approved = false`).

```
python plan_runs.py plan [--budget USD]        # cost table, checks; starts nothing
python plan_runs.py start --budget USD [RUN]   # approved runs never started (or the named ones)
python plan_runs.py status                     # table of all runs; also written to logs/status.md
python plan_runs.py resume --budget USD RUN    # relaunch with the first command, e.g. after a lost connection
```

What it enforces:

- Only runs marked `approved = true` start. The human sets that flag for each paid launch.
- Worst case per run = (cap_hours + 10 min backstop) x `price_per_hour`. `--budget`, `price_per_hour` (at least
  $1/h) and `cap_hours` must be finite numbers above 0; `true`/`false` is refused where a number is expected. A start or resume whose runs add up to
  more than `--budget` starts nothing. Every launch is recorded with its worst case and the budget it was
  checked against; `plan` shows the total of all launches so far.
- Before launching, it asks Modal for live apps (`modal app list --json`) and refuses if the same run, or another
  run of the same model, is live. With `--detach` a run keeps going after the local connection drops, so
  `status` shows it live and `resume` waits for it instead of starting a second copy. Apps started without the
  launcher are named `dygenerate-harness`, so their model is unknown: while one is live, `start` refuses unless
  `--allow-unlabeled` (use it only if that app is another model). Any live `dygen-*` app also blocks unless the
  manifest or `logs/` show it is a run of another model, so renaming or deleting a run id cannot hide a live run.
  If Modal cannot be asked, or its answer lacks `description`/`state`, nothing starts.
- No `resume` within 5 minutes of a run's last launch (`RELAUNCH_WAIT_MINUTES`: a new app can take that long to
  appear in `modal app list`), or while that launch's local `modal run` process is still running.
- At most one live run per model: all runs of a model share `responses/<model>/run_log.jsonl` on the Volume.
  Two runs in one manifest may not write the same response file.
- A dirty tracked tree is refused (the image would not be the recorded commit) unless `--allow-dirty`.
- It never passes `--fresh` and never writes to `responses/`; it reads them to count progress.
- `resume` refuses if the run's manifest entry changed since its first launch: new settings need a new run id.

Each launch is `python -m modal run --detach --name dygen-<run id> modal_app.py ...`. In modal 1.7.0, `--name`
sets the app's description, the name `modal app list` shows. Per run, in `HARNESS_SHARED/logs/`:

| File | Contents |
|---|---|
| `<run>.log` | console output of every attempt, each after a header line |
| `<run>.<n>.manifest.json` | attempt n: model, hf_id, revision, machine, dtype, vLLM version, harness commit, sha256 of `requirements-modal.txt` (newlines normalized) and of each item file, prompts, batch size, cap, samples, limit, price, worst case, command |
| `<run>.status.json` | the attempts: time, pid, command, worst case, budget checked against |
| `status.md` | the last `status` table |

## 4. Why vllm 0.34.0

- It supports Python 3.11 (vLLM requires Python >= 3.11 since 0.32) and Qwen2.5 / DeepSeek-R1-Distill-Qwen
  (Qwen2 architecture).
- Its API matches `run_vllm.py` (checked by import: `LLM`, `SamplingParams` with `seed` and `stop`,
  `get_tokenizer`). `requirements-modal.txt` is the exact package set of a WSL venv with vllm 0.34.0.
- It is not the newest release (0.35.0, 2026-12-08); 0.34.0 (2026-11-16) has been out for four weeks.
- It brings torch 2.14 built for CUDA 13.0, which needs NVIDIA driver 580 or newer. Modal's CUDA guide
  (modal.com/docs/guide/cuda, read 2026-12-14) says its latest GPU worker images have driver 620.70.10 and CUDA
  Driver API 13.5. The guide does not list drivers per GPU type; the smoke run confirms it on an L40S.

vLLM compiles kernels when it starts (torch inductor and Triton in C), so it needs gcc: the image installs
build-essential.

The image sets `VLLM_USE_FLASHINFER_SAMPLER=0` (`VLLM_ENV` in modal_app.py, recorded as `vllm_env` in
run_log.jsonl). Without it, vLLM's start-up warm-up JIT-compiles FlashInfer's sampler with the pip nvcc 13.5,
which CCCL rejects against the CUDA 13.0 runtime headers ("CUDA compiler and CUDA toolkit headers are
incompatible"): the first smoke run (2026-12-14) stopped there. Sampling does not change: vLLM 0.34 uses the
FlashInfer sampler only for batches with no per-request seed, and run_vllm.py seeds every request. Any other
run of run_vllm.py with this vLLM (for example in WSL) needs the same setting:
`export VLLM_USE_FLASHINFER_SAMPLER=0`. If the engine still fails to start, the fallback is to pin
`nvidia-cuda-nvcc`, `nvidia-cuda-crt` and `nvidia-nvvm` to 13.0.88 in requirements-modal.txt (untested).

The RTX 4060 in WSL (same architecture as the L40S, Ada, compute capability
8.9) has no C/C++ toolchain: the engine stops at startup with "Failed to find C compiler" and, with only a C
compiler, "'new' file not found". Zig's compiler is not a fix: FlashInfer builds against GNU libstdc++.
Installing build-essential needs sudo; a conda-forge GCC 12 (`gcc_linux-64=12 gxx_linux-64=12`, then `CC` and
`CXX` pointing at it) needs none but is untested.
