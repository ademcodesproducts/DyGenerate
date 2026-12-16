# repro/: data for reproduction runs, outside the main analysis

`synlogic_easy_val.jsonl` is the SynLogic-Easy validation split (270 rows, 27 tasks x 10), converted by
`python repro_synlogic.py convert` from
`https://huggingface.co/datasets/MiniMaxAI/SynLogic/resolve/bb4297b82b9c28ef39249f48386cefd5e856618a/synlogic_easy/validation.parquet`
(sha256 of the parquet: `af93af85dabf0c9d9eb47265820de6617f0cdc704df773e17a22e5e19f4fe941`).
Each row keeps the dataset's user message verbatim (`prompt_native`) and its `game_data_str` (`game_data`), which
SynLogic's verifiers read. The data is MiniMax's SynLogic dataset, released under the MIT license
(Liu et al., 2025, "SynLogic: Synthesizing Verifiable Reasoning Data at Scale for Learning Logical Reasoning and
Beyond", arXiv:2505.19641).

These files are not item files: never put them in `items/`, and never edit them by hand (reconvert instead). Runs on
them use `--responses-subdir repro_synlogic`, so their responses go to `responses/repro_synlogic/<model>/`, which the
main scoring (`score.py`) never reads. They are scored by `repro_synlogic.py score` into
`results/repro_synlogic/`. See docs/repro_synlogic.md and docs/CONTRACTS.md.
