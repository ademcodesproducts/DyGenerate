# WSL2 setup (harness environment and the RTX 4060)

vLLM does not run on native Windows, and reasoning-gym does not install there either (its dependency `pycosat`
has no Windows wheel). So the harness runs inside WSL2. This note records the working setup.

## 1. Python environment (done, 2026-12-14)

Tested on Ubuntu 26.04 in WSL2, uv 0.12.17, Python 3.11.16. There is no gcc and no sudo in this WSL, so pycosat
is compiled with Zig's C compiler from the `ziglang` pip package.

```bash
# once: the venv
uv venv --python 3.11 ~/venvs/harness
source ~/venvs/harness/bin/activate
uv pip install ziglang                      # 0.17.1 was used

# pycosat from source, with zig as the C compiler.
# Use the venv python by absolute path: uv builds in an isolated env that does not have ziglang.
P=$HOME/venvs/harness/bin/python
CC="$P -m ziglang cc" LDSHARED="$P -m ziglang cc -shared" uv pip install --no-cache pycosat   # 0.6.6
python -c "import pycosat; print(pycosat.solve([[1, -2], [2]]))"                                # [1, 2]

# everything else
cd "/mnt/c/Users/arnod/Documents/MS Berkeley/FA2026/INFO298/DyGenerate/<your worktree>"   # harness, harness-gen or harness-eval
UV_LINK_MODE=copy uv pip install -r requirements.txt
UV_LINK_MODE=copy uv pip install -r requirements-repro.txt   # SynLogic's verifiers for GEN-8 R1 (tests need them)
```

Versions this gave: reasoning-gym 0.1.25, pycosat 0.6.6, numpy 2.4.6, pandas 3.1.2, pyarrow 26.0.1, pytest 9.2.0.

Things that look wrong but are not:

- `reasoning_gym.__version__` says `0.1.19`. The installed distribution is 0.1.25
  (`importlib.metadata.version("reasoning-gym")`); upstream did not update the string.
- Importing reasoning_gym prints `SyntaxWarning: "is" with a literal` from its dependency `cellpylib`. Harmless.
- `UV_LINK_MODE=copy` only silences uv's hardlink warning (cache and target are on different file systems).

If the zig route ever fails, the fallback is a conda env from `~/miniforge3` with Python 3.11 and `pycosat`
from conda-forge, then `pip install -r requirements.txt` inside it.

## 2. Shared data folder

`HARNESS_SHARED` is set on the Windows side and passed into WSL by `WSLENV=HARNESS_SHARED/p`, so inside WSL it
arrives as `/mnt/c/.../DyGenerate/harness-shared`. It must hold `external/SynLogic` (at commit
`d8c527fd17edb739172619efb9b681805fc74b8d`) and `external/training_sets/*.parquet`; the tests that need them are
skipped otherwise.

Git does not work inside WSL in the worktrees: their `.git` file points to a Windows path
(`C:/.../harness/.git/worktrees/...`), so `git status` there says "not a git repository". Run Python in WSL and
every git command (add, commit, log) from Windows. The SynLogic clone is a normal repo, so `gen_futoshiki`'s
commit lookup on it works from WSL.

## 3. Tests

```bash
source ~/venvs/harness/bin/activate
cd "/mnt/c/Users/arnod/Documents/MS Berkeley/FA2026/INFO298/DyGenerate/<your worktree>"   # harness, harness-gen or harness-eval
python -m pytest tests -q -rs -p no:cacheprovider
```

2026-12-14: 45 passed, 0 skipped, 0 failed, 51 s (run from the mounted Windows drive).
`-p no:cacheprovider` keeps pytest from writing `.pytest_cache` into the Windows checkout; it is optional.

## 4. vLLM on the RTX 4060 (to do)

Not set up yet. To record here once done:

- Confirmation that the GPU is visible inside WSL2 (the Windows NVIDIA driver provides CUDA; do not install a
  separate Linux driver).
- The pinned vllm version from requirements.txt.
- Model settings that fit 8 GB: a 3B model in fp16 (about 6 GB), tensor-parallel size 1, max model length around
  4096, memory utilisation around 0.9. If it does not fit: shorter max model length, fewer parallel sequences, or
  move the 3B models to Kaggle or Modal.
- Measured numbers from the smoke test: tokens per second and average output length per model.
