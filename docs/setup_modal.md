# Modal setup (L40S runs of run_vllm.py)

`modal_app.py` runs `run_vllm.py` for one model on a Modal L40S (48 GB) and brings the responses back to
`HARNESS_SHARED/responses/<model>/` in the layout of docs/CONTRACTS.md section 2. Every `modal run` rents a GPU
and costs money.

## 1. Client (where you type `modal run`)

- Python with `modal` installed (client 1.7.0 was used) and a token in `~/.modal.toml` (`modal token new`).
- `HARNESS_SHARED` set to the shared data folder, so pulled responses land where `score.py` reads them.
- Run from the root of the checkout whose `items/` you want: the image ships that checkout's code and items.
- Use `python -m modal ...`. A venv that was moved keeps console-script launchers (`modal.exe`) that point at
  its old path and fail without a message.

## 2. What runs where

| Step | Where | Notes |
|---|---|---|
| check model, items, prompts | local | fails before any GPU time; the model must fit the `modal_l40s` profile |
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
- A run stops after 8 hours (`TIMEOUT_HOURS`); rerun to continue. Functions are preemptible (Modal's default);
  a preempted run resumes the same way.
- No Hugging Face token is passed. Only `llama3.2-3b-instruct` is gated; running it here would need a token as
  a Modal secret, which is not set up.

## 3. Smoke run

```
python -m modal run modal_app.py --model qwen2.5-7b-instruct \
    --items items/futoshiki_synlogic_eval_smoke.jsonl,items/futoshiki_reasoning_gym_eval_smoke.jsonl \
    --limit 5
```

5 items from each of the two Futoshiki smoke files, both prompt versions (the default `--prompts
native,canonical`), 1 sample each: 20 responses in `responses/qwen2.5-7b-instruct/`.

## 4. Why vllm 0.34.0

- It supports Python 3.11 (vLLM requires Python >= 3.11 since 0.32) and Qwen2.5 / DeepSeek-R1-Distill-Qwen
  (Qwen2 architecture).
- It ran `run_vllm.py` on an RTX 4060, which has the L40S's architecture (Ada, compute capability 8.9), and
  `requirements-modal.txt` is the exact package set of that venv.
- It is not the newest release (0.35.0, 2026-12-08); 0.34.0 (2026-11-16) has been out for four weeks.
- It brings torch 2.14 built for CUDA 13.0, which needs NVIDIA driver 580 or newer on the host. Modal's driver
  version was not checked (that needs a running container); the smoke run shows it.

vLLM compiles kernels at startup and needs a C compiler: the image installs build-essential. In WSL, where
there is no gcc and no sudo, point `CC` at Zig: a script `zigcc` containing
`exec <venv>/bin/python -m ziglang cc "$@"`, then `export CC=<path to zigcc>` (see setup_wsl.md for ziglang).
