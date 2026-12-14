# Harness: notes for Claude Code

The evaluation harness for Exp 0 and Exp 1: do models RL-trained on a puzzle generator score higher on that
generator than on an independent generator of the same task? README.md describes the pipeline
(make_items → run_vllm → score → analyze) and its known limitations.

- **Settings:** every path, seed, model and grid value is in `config.py`. Change experiments there, not in other
  files.
- **Contracts:** the formats passed between stages (item files, response files, `scores.csv`) and the
  answer-reading rules are in `docs/CONTRACTS.md`. Code that writes or reads them must match it.
- **Item files:** never edit one in `items/` by hand. Fix the generator adapter and regenerate with
  `make_items.py`.
- **Scoring:** always uses our own checkers in `verify.py`. The generators' own verifiers are used only for the
  cross-check.
- **Environment:** reasoning-gym (via `pycosat`) and vLLM do not install on native Windows. Run the harness
  and the full test suite on Linux or WSL (`docs/setup_wsl.md`): `python -m pytest tests -q`.
- **Untracked data:** set `HARNESS_SHARED` to keep responses, results and external clones outside the checkout
  (shared between git worktrees). Without it, they live in the checkout.
- **Results:** report as measured: counts, failures and skipped tests included.
