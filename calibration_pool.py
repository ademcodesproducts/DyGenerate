"""Offline CALIB-0 builder. Run from a clean checkout with local training data."""

from collections import Counter

import config
import items
import make_items
import train_grpo
import training_sets


def excluded(task):
    if not config.TRAINING_SETS[task]["path"].is_file():
        raise FileNotFoundError("need local public training parquet")
    seen = training_sets.training_hashes(task)
    if not seen:
        raise ValueError("empty public exclusion set")
    for path in config.ITEMS_DIR.glob(f"{task}_*.jsonl"):
        if "_calib_" not in path.name:
            seen.update(
                items.canonical_hash(task, it["puzzle"])
                for it in items.read_jsonl(path)
            )
    if task == "countdown":
        for path in (train_grpo.POOL, train_grpo.A_POOL):
            seen.update(
                items.canonical_hash(
                    task, items.canonical_countdown(r["numbers"], r["target"])
                )
                for r in items.read_jsonl(path)
            )
    return seen


def generate(task_filter=None):
    """Memoize only the external Git lookup while sampling this fixed checkout."""
    import gen_futoshiki

    lookup = gen_futoshiki.synlogic_commit
    revision = lookup()
    if "unknown" in revision:
        raise ValueError("missing SynLogic revision")
    gen_futoshiki.synlogic_commit = lambda: revision
    try:
        for path, rows in _draw(task_filter):
            if lookup() != revision:
                raise ValueError("SynLogic revision changed during generation")
            yield path, rows
    finally:
        gen_futoshiki.synlogic_commit = lookup


def _draw(task_filter):
    import reasoning_gym  # noqa: F401

    start, end = config.SEED_RANGES["calib"]
    for ti, task in enumerate(("countdown", "futoshiki")):
        if task_filter and task != task_filter:
            continue
        seen = excluded(task)
        target = 600 // len(make_items.cells(task))
        for gi, gen in enumerate(config.TASKS[task]["generators"]):
            pools = {"screen": [], "fit": [], "validation": []}
            for si, split in enumerate(("fit", "validation")):
                for ci, (size, level) in enumerate(make_items.cells(task)):
                    low = (
                        start
                        + ci * config.SEEDS_PER_CELL
                        + (4 * ti + 2 * gi + si) * 12500
                    )
                    if low + 12500 > end:
                        raise ValueError("outside calibration block")
                    kept = 0
                    rejected = Counter()
                    for seed in range(low, low + 12500):
                        it, reason = make_items.make_one(
                            task, gen, size, level, seed, "calib"
                        )
                        if it is None:
                            rejected[reason] += 1
                            continue
                        h = items.canonical_hash(task, it["puzzle"])
                        if h in seen:
                            rejected["collision"] += 1
                            continue
                        seen.add(h)
                        pools["screen" if not si and kept < 10 else split].append(it)
                        kept += 1
                        if kept == target:
                            break
                    print(task, gen, split, size, level, kept, rejected, flush=True)
                    if kept != target:
                        raise ValueError("calibration seed block exhausted")
            for name, rows in pools.items():
                yield config.ITEMS_DIR / f"{task}_{gen}_calib_{name}.jsonl", rows


def validate(write=False):
    """Audit saved banks independently of generation. Optionally emit sidecars."""
    import json

    import solve

    all_ids, seeds = set(), set()
    for ti, task in enumerate(("countdown", "futoshiki")):
        seen = excluded(task)
        cells = make_items.cells(task)
        n = 600 // len(cells)
        for gi, gen in enumerate(config.TASKS[task]["generators"]):
            for name, count in (("screen", 10), ("fit", n - 10), ("validation", n)):
                path = config.ITEMS_DIR / f"{task}_{gen}_calib_{name}.jsonl"
                rows = items.read_jsonl(path)
                groups = Counter()
                commits = {it["commit"] for it in rows}
                if len(commits) != 1 or "unknown" in next(iter(commits)):
                    raise ValueError(f"invalid source in {path}")
                for it in rows:
                    cell = (it["params"]["size"], it["params"]["level"])
                    seed = it["seed"]
                    block = 4 * ti + 2 * gi + int(name == "validation")
                    low = (
                        config.SEED_RANGES["calib"][0]
                        + cells.index(cell) * config.SEEDS_PER_CELL
                        + 12500 * block
                    )
                    h = items.canonical_hash(task, it["puzzle"])
                    if (
                        it["task"] != task
                        or it["generator"] != gen
                        or it["purpose"] != "calib"
                        or it["id"] != items.item_id(task, gen, it["puzzle"])
                        or not low <= seed < low + 12500
                        or seed in seeds
                        or h in seen
                        or it["id"] in all_ids
                        or not solve.reference_passes(it)
                    ):
                        raise ValueError(
                            f"invalid, overlapping or unsolved puzzle {it['id']}"
                        )
                    seen.add(h)
                    all_ids.add(it["id"])
                    seeds.add(seed)
                    groups[cell] += 1
                if groups != {cell: count for cell in cells}:
                    raise ValueError(f"unbalanced {path.name}")
                summary = {
                    "file": path.name,
                    "task": task,
                    "generator": gen,
                    "purpose": "calib",
                    "size": f"calib_{name}",
                    "items": len(rows),
                    "per_cell_target": count,
                    "commit": next(iter(commits)),
                    "seed_range": list(config.SEED_RANGES["calib"]),
                    "cells": {
                        f"{s},{lv}": {"kept": k, "region": items.region(task, s, lv)}
                        for (s, lv), k in groups.items()
                    },
                    "unique_share": sum(it["n_solutions"] == 1 for it in rows)
                    / len(rows)
                    if task == "futoshiki"
                    else None,
                    "sha256": train_grpo.digest(path),
                }
                side = path.with_suffix(".summary.json")
                if write:
                    side.write_text(
                        json.dumps(summary, indent=2) + "\n",
                        encoding="utf8",
                        newline="\n",
                    )
                if json.loads(side.read_text(encoding="utf8")) != summary:
                    raise ValueError(f"summary mismatch {side}")
                print(path.name, len(rows), summary["sha256"], flush=True)
    return len(all_ids)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument(
        "--task",
        choices=list(config.TASKS),
        help="rebuild one task when the other is already present",
    )
    args = parser.parse_args()
    if args.check or args.summarize:
        validate(write=args.summarize and not args.check)
        raise SystemExit(0)
    for path, rows in generate(args.task):
        if path.exists():
            if items.read_jsonl(path) != rows:
                raise ValueError(f"refusing to overwrite {path}")
        else:
            items.write_jsonl(path, rows)
    validate(write=True)
