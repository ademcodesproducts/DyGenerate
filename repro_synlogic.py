"""GEN-8 R1: reproduce SynLogic-7B's reported SynLogic-Val score (paper Table 2: 44.4, avg@8, SynLogic-Easy validation)
under SynLogic's own prompts and verifiers. Kept apart from the main analysis (docs/repro_synlogic.md, CONTRACTS 5).

    python repro_synlogic.py convert PARQUET        # validation parquet -> repro/synlogic_easy_val.jsonl (committed)
    python repro_synlogic.py score [MODEL ...]      # responses/repro_synlogic/<model>/ -> results/repro_synlogic/

Generation goes through the usual path with `--responses-subdir repro_synlogic` (run_vllm.py, modal_app.py,
plan_runs.py): prompt version "native" is the dataset's user message, verbatim, in the model's chat template. Responses
then live in responses/repro_synlogic/<model>/, where score.py (responses/*/*.jsonl) never reads them.

Scoring uses SynLogic's own verifiers (the clone at config.SYNLOGIC_DIR; needs requirements-repro.txt) in two ways:
- gated: SynLogic's training reward (docs/reward_example.py): the response must start with <think>, end with
  </answer> and hold exactly one of each tag; then the verifier judges the answer;
- ungated: the verifier alone, on the same extracted answer.
The answer is extracted as reward_example.py does: the text after the first </think> (up to a second one, if any),
then the first <answer>...</answer> in it, else that whole text.
"""

import argparse
import ast
import contextlib
import importlib
import io
import json
import sys
from pathlib import Path

import numpy as np

import config
import items

DATASET = "MiniMaxAI/SynLogic"
REVISION = "bb4297b82b9c28ef39249f48386cefd5e856618a"  # dataset commit read on 2026-12-16 (license: MIT)
SOURCE_FILE = "synlogic_easy/validation.parquet"
SOURCE_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{SOURCE_FILE}"

REPRO_DIR = config.ROOT / "repro"
VAL_FILE = REPRO_DIR / "synlogic_easy_val.jsonl"
RESPONSES_SUBDIR = "repro_synlogic"
PROMPT_VERSION = "native"  # the dataset's own user message
WRAPPER_VERSION = "synlogic-val"
TASK = "synlogic_val"

# Paper Table 2, SynLogic-Val (Easy for 7B models), avg@8, in percent.
REPORTED = {"synlogic-7b": 44.4, "qwen2.5-7b-instruct": 9.0, "qwen2.5-7b": 2.8}
TOLERANCE = 6.0  # points; accepted by the lead (GEN-8): within +/-6 and the 95% interval contains the reported value
INSTRUCT_BELOW = 15.0
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 0


def results_dir():
    return config.RESULTS_DIR / RESPONSES_SUBDIR


def responses_dir(model):
    return config.RESPONSES_DIR / RESPONSES_SUBDIR / model


def base_model(model):
    """synlogic-7b-16k -> synlogic-7b: the registry name the paper's number belongs to."""
    for suffix in ("-16k",):
        if model.endswith(suffix):
            return model[: -len(suffix)]
    return model


# ---------------------------------------------------------------- convert


def convert(parquet_path, out_path=VAL_FILE):
    import pandas as pd

    df = pd.read_parquet(parquet_path)
    rows = []
    for i, r in enumerate(df.itertuples()):
        messages = list(r.prompt)
        if len(messages) != 1 or messages[0]["role"] != "user":
            raise ValueError(f"row {i}: expected one user message, got {[m['role'] for m in messages]}")
        task = r.data_source.removeprefix("val/")
        rows.append({
            "id": f"synlogic-val-{i:03d}-{task}",
            "task": TASK,
            "data_source": task,
            "purpose": "repro",
            "prompt_native": messages[0]["content"],
            "wrapper_version": WRAPPER_VERSION,
            "game_data": r.extra_info["game_data_str"],
            "source": {"dataset": DATASET, "revision": REVISION, "file": SOURCE_FILE, "row": i},
        })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    items.write_jsonl(out_path, rows)
    return rows


# ---------------------------------------------------------------- SynLogic's verifiers and reward


def verifier_classes(tasks):
    """{task: verifier class} for the given tasks, read from SynLogic's task2verifier.py without importing it
    (importing it loads every verifier; only the ones needed are imported here)."""
    syn = str(config.SYNLOGIC_DIR)
    if syn not in sys.path:
        sys.path.insert(0, syn)
    tree = ast.parse((config.SYNLOGIC_DIR / "task2verifier.py").read_text(encoding="utf-8"))
    module_of = {a.asname or a.name: n.module for n in tree.body if isinstance(n, ast.ImportFrom) for a in n.names}
    class_of = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "verifier_classes":
            for key, value in zip(node.value.keys, node.value.values):
                if key is not None:  # skip ** unpacking of the BBH and BBEH tables
                    class_of[key.value] = value.id
    out = {}
    for task in sorted(set(tasks)):
        if task not in class_of:
            raise KeyError(f"no SynLogic verifier for task {task}")
        out[task] = getattr(importlib.import_module(module_of[class_of[task]]), class_of[task])
    return out


def format_ok(response):
    """reward_example.py's format check."""
    return (
        response.startswith("<think>")
        and response.endswith("</answer>")
        and response.count("<think>") == 1
        and response.count("</think>") == 1
        and response.count("<answer>") == 1
        and response.count("</answer>") == 1
    )


def extract_answer(response):
    """reward_example.py's _extract_solution_with_thought."""
    output = response.split("</think>")[1] if "</think>" in response else response
    start = output.find("<answer>")
    end = output.find("</answer>", start + len("<answer>")) if start >= 0 else -1
    if start >= 0 and end >= 0:
        return output[start + len("<answer>"): end].strip()
    return output


def judge(verifier, game_data, response):
    """(format_ok, correct_ungated, correct_gated, error). A verifier exception counts as incorrect."""
    from base.data import Data

    fmt = format_ok(response)
    error = ""
    try:
        with contextlib.redirect_stdout(io.StringIO()):  # SynLogic's verifiers print their reasons
            ok = bool(verifier.verify(Data.from_json_str(game_data), extract_answer(response)))
    except Exception as exc:  # noqa: BLE001 - SynLogic's verifiers raise on many malformed answers
        ok, error = False, f"{type(exc).__name__}: {exc}"[:200]
    return fmt, ok, ok and fmt, error


# ---------------------------------------------------------------- score


def score_model(model, val_rows, classes):
    by_id = {r["id"]: r for r in val_rows}
    path = responses_dir(model) / f"{VAL_FILE.stem}_{PROMPT_VERSION}.jsonl"
    rows = []
    for rec in items.read_jsonl(path):
        item = by_id.get(rec["item_id"])
        if item is None:
            continue
        verifier = classes[item["data_source"]]()
        fmt, ungated, gated, error = judge(verifier, item["game_data"], rec["text"])
        rows.append({
            "model": model, "item_id": rec["item_id"], "data_source": item["data_source"], "sample": rec["sample"],
            "format_ok": int(fmt), "correct_ungated": int(ungated), "correct_gated": int(gated),
            "finish_reason": rec["finish_reason"], "gen_tokens": rec["gen_tokens"], "error": error,
        })
    return rows


def item_means(df, column):
    return df.groupby("item_id")[column].mean()


def avg_at_k(df, column, reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED):
    """Mean over items of the per-item mean over samples (avg@k), in percent, with a 95% bootstrap interval over
    items."""
    m = item_means(df, column).to_numpy()
    rng = np.random.default_rng(seed)
    boot = m[rng.integers(0, len(m), size=(reps, len(m)))].mean(axis=1)
    return 100 * m.mean(), 100 * np.percentile(boot, 2.5), 100 * np.percentile(boot, 97.5)


def verdict(model, gated, ungated, n_items=None, n_total=None):
    """The criterion of docs/repro_synlogic.md, only when every validation item has responses."""
    reported = REPORTED.get(base_model(model))
    if reported is None:
        return "no reported number"
    if n_items is not None and n_total is not None and n_items < n_total:
        return f"INCOMPLETE: {n_items} of {n_total} items have responses; no verdict (the paper's number covers all)"
    est, lo, hi = gated
    if base_model(model) == "synlogic-7b":
        ok = abs(est - reported) <= TOLERANCE and lo <= reported <= hi
        text = "REPRODUCED" if ok else "NOT reproduced"
        if not ok and min(gated[0], ungated[0]) <= reported <= max(gated[0], ungated[0]):
            text += " (gated and ungated bracket the reported value: the format rule decides)"
        return f"{text}: gated {est:.1f} [{lo:.1f}, {hi:.1f}] vs reported {reported} (criterion +/-{TOLERANCE:g})"
    if base_model(model) == "qwen2.5-7b-instruct":
        ok = est < INSTRUCT_BELOW
        return f"{'as reported' if ok else 'NOT as reported'}: gated {est:.1f} (reported {reported}; criterion < {INSTRUCT_BELOW:g})"
    return f"gated {est:.1f} [{lo:.1f}, {hi:.1f}] vs reported {reported} (no criterion set)"


def report(df, n_total):
    lines = ["# R1: SynLogic-Easy validation under SynLogic's own prompts and verifiers", "",
             f"Data: {DATASET} at {REVISION}, {SOURCE_FILE} ({df.item_id.nunique()} items with responses).",
             "avg@k: mean over items of the mean over that item's samples; 95% bootstrap interval over items.", ""]
    lines += ["| model | samples/item | gated avg@k | ungated avg@k | format ok | truncated | verdict |",
              "|---|---|---|---|---|---|---|"]
    per_task = []
    for model, sub in df.groupby("model"):
        g, u = avg_at_k(sub, "correct_gated"), avg_at_k(sub, "correct_ungated")
        k = sub.groupby("item_id").size()
        lines.append(
            f"| {model} | {k.min()}-{k.max()} | {g[0]:.1f} [{g[1]:.1f}, {g[2]:.1f}] | {u[0]:.1f} [{u[1]:.1f}, {u[2]:.1f}] | "
            f"{100 * sub.format_ok.mean():.0f}% | {100 * (sub.finish_reason == 'length').mean():.0f}% | {verdict(model, g, u, sub.item_id.nunique(), n_total)} |"
        )
        for task, t in sub.groupby("data_source"):
            per_task.append({"model": model, "task": task, "items": t.item_id.nunique(),
                             "gated": round(100 * item_means(t, "correct_gated").mean(), 1),
                             "ungated": round(100 * item_means(t, "correct_ungated").mean(), 1),
                             "format_ok": round(100 * t.format_ok.mean(), 1)})
    lines += ["", "Futoshiki: 6 of its 10 validation puzzles are unsolvable, so its accuracy cannot exceed 40% "
              "(docs/repro_synlogic.md section 3).", ""]
    return "\n".join(lines), per_task


def score(models):
    import pandas as pd

    val_rows = items.read_jsonl(VAL_FILE)
    classes = verifier_classes(r["data_source"] for r in val_rows)
    rows = []
    for model in models:
        rows += score_model(model, val_rows, classes)
    if not rows:
        raise SystemExit("no responses found under " + str(config.RESPONSES_DIR / RESPONSES_SUBDIR))
    df = pd.DataFrame(rows)
    out = results_dir()
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "scores.csv", index=False)
    text, per_task = report(df, len(val_rows))
    pd.DataFrame(per_task).to_csv(out / "per_task.csv", index=False)
    (out / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("convert")
    c.add_argument("parquet", help=f"the validation parquet, from {SOURCE_URL}")
    s = sub.add_parser("score")
    s.add_argument("models", nargs="*", help="default: every model folder under responses/repro_synlogic/")
    args = ap.parse_args(argv)
    if args.command == "convert":
        rows = convert(args.parquet)
        print(f"{len(rows)} rows, {len({r['data_source'] for r in rows})} tasks -> {VAL_FILE}")
    else:
        root = config.RESPONSES_DIR / RESPONSES_SUBDIR
        models = args.models
        if not models and root.is_dir():
            models = sorted(p.name for p in root.iterdir() if p.is_dir())
        score(models)


if __name__ == "__main__":
    main()
