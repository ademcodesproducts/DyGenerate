"""Exploratory reciprocal Countdown pilot. Run with the H and A stage directories."""

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

import train_grpo as pilot

CELLS = [(g, s) for g in (pilot.HOME, pilot.AWAY) for s in (3, 4)]


class ArmResult(NamedTuple):
    report: dict
    rates: dict
    gains: dict
    pairs: dict


def read_arm(directory, arm, dev):
    report = json.loads((directory / "report.json").read_text())
    stage = pilot.STAGE_3B if arm == "H" else pilot.STAGE_A
    if (
        not report.get("evaluation_complete")
        or report.get("primary_prompt") != "training"
        or report.get("settings") != pilot.plan(stage)
        or (arm == "A" and report.get("parent_sha256") != pilot.PARENT_SHA)
    ):
        raise ValueError(f"missing or incompatible primary result for {arm}")
    rates = {
        (r["generator"], r["size"], r["model"]): r["accuracy"] for r in report["cells"]
    }
    if (
        len(report["cells"]) != 8
        or set(rates) != {(g, s, m) for g, s in CELLS for m in ("C", arm)}
        or not all(0 <= x <= 1 for x in rates.values())
    ):
        raise ValueError("invalid cell table")
    gains = {k: rates[*k, arm] - rates[*k, "C"] for k in CELLS}
    if not np.isclose(np.mean(list(gains.values())), report["gain"]):
        raise ValueError("reported gain disagrees with cells")
    path = directory / "scores.csv"
    pairs = {}
    if path.exists():
        rows = pd.read_csv(path)
        rows = rows[rows.prompt_version == "training"]
        if (
            len(rows) != 2 * len(dev)
            or not rows.correct.isin([0, 1]).all()
            or not rows["sample"].eq(0).all()
            or set(rows.model) != {"C", arm}
        ):
            raise ValueError("invalid primary scores")
        for key in CELLS:
            part = rows[(rows.generator == key[0]) & (rows["size"] == key[1])]
            table = part.pivot(
                index="item_id", columns="model", values="correct"
            ).sort_index()
            if (
                set(table.index) != {i for i, k in dev.items() if k == key}
                or table.isna().any().any()
                or any(
                    not np.isclose(table[m].mean(), rates[*key, m]) for m in ("C", arm)
                )
            ):
                raise ValueError("scores do not match fixed items or report")
            pairs[key] = table
    return ArmResult(report, rates, gains, pairs)


def compare(home, away, draws=20000):
    dev = {
        it["id"]: (it["generator"], it["params"]["size"])
        for it in pilot.development(pilot.STAGE_A)
    }
    arms = {"H": read_arm(home, "H", dev), "A": read_arm(away, "A", dev)}
    rng = np.random.default_rng(pilot.SEED + 2)
    estimates = {}
    for key in CELLS:
        if arms["H"].rates[*key, "C"] != arms["A"].rates[*key, "C"]:
            raise ValueError("parent rates differ")
        if all(data.pairs for data in arms.values()) and not arms["H"].pairs[
            key
        ].C.equals(arms["A"].pairs[key].C):
            raise ValueError("parent outcomes differ by item")
        # Share each within-cell item draw across C, H and A. Cells are independent.
        n = sum(cell == key for cell in dev.values())
        idx = rng.integers(n, size=(draws, n))
        for arm, (_, _, gains, pairs) in arms.items():
            samples = None
            if pairs:
                table = pairs[key]
                diff = table[arm].to_numpy(float) - table.C.to_numpy(float)
                samples = diff[idx].mean(axis=1)
            estimates[arm, key] = gains[key], samples

    def contrast(x, y, scale=1):
        return (
            (x[0] - y[0]) * scale,
            None if x[1] is None or y[1] is None else (x[1] - y[1]) * scale,
        )

    def show(x):
        return {
            "pp": round(100 * x[0], 6),
            "ci90_pp": None
            if x[1] is None
            else np.round(np.percentile(x[1] * 100, [5, 95]), 6).tolist(),
        }

    cells = [
        {
            "generator": g,
            "size": s,
            **{arm: show(estimates[arm, (g, s)]) for arm in arms},
        }
        for g, s in CELLS
    ]
    gaps = {}
    for arm in arms:
        for size in (3, 4):
            gaps[arm, size] = contrast(
                estimates[arm, (pilot.HOME, size)], estimates[arm, (pilot.AWAY, size)]
            )
        gaps[arm, "mean"] = tuple(
            None if a is None else (a + b) / 2
            for a, b in zip(gaps[arm, 3], gaps[arm, 4])
        )
    interactions = []
    for size in (3, 4, "mean"):
        h, a = gaps["H", size], gaps["A", size]
        interactions.append(
            {
                "size": size,
                "H": show(h),
                "A": show(a),
                "H_minus_A": show(contrast(h, a)),
                "half_interaction": show(contrast(h, a, 0.5)),
            }
        )
    return {
        "scope": "Exploratory primary prompt, one seed per arm. Fixed-item bootstrap only. Null intervals indicate unavailable paired scores.",
        "updates": {
            arm: data.report["completed_updates"] for arm, data in arms.items()
        },
        "gain_vs_C": cells,
        "R_cell_tinyzero_minus_reasoning_gym": interactions,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("home", type=Path)
    cli.add_argument("away", type=Path)
    args = cli.parse_args()
    print(json.dumps(compare(args.home, args.away), indent=2, allow_nan=False))
