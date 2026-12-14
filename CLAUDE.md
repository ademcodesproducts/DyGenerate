# Harness: multi-agent working rules

This repo is the evaluation harness for "Ability Recovery Under Contamination" (Exp 0 and Exp 1: do models
RL-trained on a puzzle generator score higher on it than on an independent generator?). Read README.md for
the pipeline and `C:\Users\arnod\Documents\MS Berkeley\FA2026\INFO298\DyGenerate\harness\idea.txt` for the research plan.

Three Claude sessions work on it at once, each in its own git worktree. Your `CLAUDE.local.md` says which one
you are. The human is the project lead: they approve plans, spending and merges.

## Layout

| Path (under `C:\Users\arnod\Documents\MS Berkeley\FA2026\INFO298\DyGenerate\`) | Who | Branch |
|---|---|---|
| `harness\` | lead agent | `lookups` (integration branch) |
| `harness-gen\` | gen lane | `lane/gen` |
| `harness-eval\` | eval lane | `lane/eval` |
| `harness-shared\` | everyone, outside git | none |

`harness-shared\` holds what git does not track: `BOARD.md` (the task board), `responses\`, `results\` and
`external\` (SynLogic clone, training-set parquet files). `config.py` finds it through the `HARNESS_SHARED`
environment variable, which each worktree's `.claude\settings.local.json` sets. Item files are committed, so
they stay in each checkout's `items\` and reach other lanes through merges.

## Who owns what

Edit only files your lane owns. For anything else, message the lead.

| Lane | Owns |
|---|---|
| gen | `gen_futoshiki.py`, `gen_countdown.py`, `make_items.py`, `solve.py`, `training_sets.py`, `run_vllm.py`, Modal code (`modal_app.py`), `items\`, `docs\setup_*.md`, tests for these |
| eval | `parse.py`, `verify.py`, `score.py`, `analyze.py`, results and plots, tests for these |
| lead | `config.py`, `items.py` (the item schema), `prompts.py`, `README.md`, `CLAUDE.md`, `docs\CONTRACTS.md`, `docs\lookups.md`, `tests\conftest.py`, `requirements.txt` |

A lane that needs a change in a lead-owned file asks first. If the lead agrees, the lane makes it in its own
branch and lists it in its READY message.

## Task board

`harness-shared\BOARD.md` is the single source of truth for tasks. Only the lead writes it; lanes read it.
Task states: `proposed` (waiting for the human) → `approved` → `in progress` → `review` → `merged`.
A lane works only on `approved` tasks assigned to it.

## Messages

Sessions talk with SendMessage. Names are on the board under "Sessions"; if a name does not answer, run
ListAgents. Keep messages short, start with one of these words, and put detail in commits or files:

- `HELLO <lane>`: you started; send it to the lead with your session name.
- `CLAIM <task>`: you are starting an approved task.
- `READY <task> <commit>`: done, tests pass, ready for review. Say what changed and what you checked.
- `BLOCKED <task>`: what stops you and what you need.
- `QUESTION <task>`: a decision you cannot make yourself.
- `CONTRACT <task>`: you need a schema or `config.py` change (see docs\CONTRACTS.md).
- `REBASE`: from the lead: rebase your branch onto `lookups`.

Lanes may message each other directly about data handoffs (for example "pilot items committed at abc123"),
copying the lead. Anything that changes a plan goes through the lead.

## Rules

- Never merge into `lookups`, never push, and never start a paid Modal job. Ask the lead, who asks the human.
- Run `python -m pytest tests -q` before READY. Report skipped tests and why.
- Commit on your own branch in small commits. End commit messages with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Never edit an item file by hand: fix the adapter and regenerate.
- Report results as measured: counts, failures and skips included.

## Environment

- Windows Python: `C:\Users\arnod\Documents\MS Berkeley\FA2026\INFO298\DyGenerate\harness\.venv` (Python 3.11).
  reasoning-gym does not import there yet: its dependency `pycosat` has no Windows wheel.
- WSL Ubuntu: `~/venvs/harness` (Python 3.11, created with uv; setup in docs\setup_wsl.md). The full test
  suite passes only there. The RTX 4060 is visible there. vLLM runs only on Linux (WSL, Kaggle or Modal).
  `WSLENV` passes `HARNESS_SHARED` into WSL as a Linux path.
- Git does not work inside WSL in these worktrees: their `.git` file points to a Windows path. Run Python in WSL
  and every git command from Windows.
