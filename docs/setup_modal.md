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
- Its API matches `run_vllm.py` (checked by import: `LLM`, `SamplingParams` with `seed` and `stop`,
  `get_tokenizer`). `requirements-modal.txt` is the exact package set of a WSL venv with vllm 0.34.0.
- It is not the newest release (0.35.0, 2026-12-08); 0.34.0 (2026-11-16) has been out for four weeks.
- It brings torch 2.14 built for CUDA 13.0, which needs NVIDIA driver 580 or newer. Modal's CUDA guide
  (modal.com/docs/guide/cuda, read 2026-12-14) says its latest GPU worker images have driver 620.70.10 and CUDA
  Driver API 13.5. The guide does not list drivers per GPU type; the smoke run confirms it on an L40S.

vLLM compiles kernels when it starts (torch inductor and Triton in C, FlashInfer's sampler in C++ with nvcc),
so it needs gcc and g++: the image installs build-essential.

Not yet run end to end on any GPU. The RTX 4060 in WSL (same architecture as the L40S, Ada, compute capability
8.9) has no C/C++ toolchain: the engine stops at startup with "Failed to find C compiler" and, with only a C
compiler, "'new' file not found". Zig's compiler is not a fix: FlashInfer builds against GNU libstdc++.
Installing build-essential needs sudo; a conda-forge GCC 12 (`gcc_linux-64=12 gxx_linux-64=12`, then `CC` and
`CXX` pointing at it) needs none but is untested.
