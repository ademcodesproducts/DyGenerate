"""Turns results/scores.csv into the Exp 1 numbers and plots that decide Gate A.

    python analyze.py

Definitions (all per task and prompt version):
  item accuracy   mean over an item's samples
  cell accuracy   mean over a cell's items (cell = generator x size x level)
  G1              home generator, inside range B        (what dynamic benchmarks report today)
  G2              home generator, beyond range B
  G4              away generator(s), every cell
  gold            G2 and G4 cells pooled
  Set accuracies weight every cell equally.
  home advantage  mean over in-range cells of (home cell - away cell), same size and level
  DiD             home advantage of the exposed model minus that of its parent / each broad model
Uncertainty: bootstrap over items within each cell (2000 reps); an item's samples move together, and
the same resampled items are used for every model, so differences between models are paired. Every
(task, prompt version) analysis starts from the same seed, so the correct_lenient rerun draws exactly
the same resamples as the main one and the two sets of intervals are paired too.
"No difference" needs the 90% interval inside +/- EQUIVALENCE_MARGIN (an equivalence test), never
just a 95% interval that crosses zero.
Every result uses scores.csv's `correct`. sensitivity.csv repeats home advantage and DiD with
`correct_lenient` (answers given only as \\boxed{...} also count), next to each model's boxed_only rate,
so a model is never ranked low only for its answer format.
solution_counts.csv (Futoshiki only, a secondary check, never a headline): SynLogic's home puzzles often
have 2+ solutions while Reasoning Gym's have 1, so it splits home items by n_solutions. It reports the
ease check (multi minus unique accuracy) and home advantage and DiD per group, in cells where both home
groups have at least MIN_ITEMS_PER_GROUP items, with the same paired bootstrap.
Truncation (EVAL-10, docs/truncation_analysis.md): a truncated answer counts as wrong, the primary rule.
truncation.csv gives, per model, the in-range answers truncated on the home and away side (Wilson 95%) and the
home minus away truncation gap (equal-weight over in-range cells, like the home advantage). did.csv adds, after
its own columns, a truncation check on each DiD: the difference of the two models' truncation gaps, a
truncation_sensitive flag (its 95% interval excludes 0), the DiD over completed answers only (it selects on
finishing, so it is a check, not a replacement) and the smallest common solve rate r of truncated answers at
which a positive or negative DiD's 95% interval reaches 0 (inf: not even at r = 1). These checks reuse the main
analysis's item draws exactly, so their intervals are paired with the main ones.
"""

import argparse
import itertools
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

warnings.filterwarnings("ignore", category=RuntimeWarning)  # nanmean over empty slices

# EVAL-5: a home Futoshiki cell enters the solution-count analysis only with this many items in each group.
MIN_ITEMS_PER_GROUP = 10

# EVAL-10: why truncated = wrong stays the primary rule (measured in EVAL-9, docs/truncation_analysis.md).
TRUNCATION_RULE = (
    "Truncated answers (cut off at the token limit) count as wrong: the primary rule, used in every result above. "
    "Evidence (EVAL-9, docs/truncation_analysis.md): when the Countdown pilot's three 3B models were rerun with 4x "
    "the token budget (4,096 tokens), the in-range answers the pilot had truncated were solved in 0 of 70 exact "
    "continuations and 10 of 97 fresh samples, and almost all truncated answers were repetition loops."
)
Z95 = 1.959963984540054
R_GRID = np.linspace(0, 1, 101)


def item_level(df, value="correct"):
    keys = [
        "model",
        "role",
        "task",
        "generator",
        "home_away",
        "region",
        "size",
        "level",
        "prompt_version",
        "item_id",
    ]
    return df.groupby(keys, dropna=False)[value].mean().rename("acc").reset_index()


def cell_table(items_df):
    keys = [
        "model",
        "role",
        "task",
        "generator",
        "home_away",
        "region",
        "size",
        "level",
        "prompt_version",
    ]
    return (
        items_df.groupby(keys, dropna=False)["acc"]
        .agg(acc="mean", n_items="count")
        .reset_index()
    )


# ---------------------------------------------------------------- bootstrap engine


def cell_matrices(sub, models):
    """(generator, size, level) -> items x models matrix of item accuracies (NaN where a model has no answer)."""
    mats = {}
    for key, g in sub.groupby(["generator", "size", "level"]):
        wide = g.pivot_table(
            index="item_id", columns="model", values="acc", aggfunc="mean"
        )
        mats[key] = wide.reindex(columns=models).to_numpy(dtype=float)
    return mats


def bootstrap_cell_means(mats, reps, rng):
    point = {k: np.nanmean(m, axis=0) for k, m in mats.items()}
    boot = {}
    for k, m in mats.items():
        idx = rng.integers(0, len(m), size=(reps, len(m)))
        boot[k] = np.nanmean(m[idx], axis=1)  # reps x models
    return point, boot


def set_mean(means, keys):
    arrs = [means[k] for k in keys if k in means]
    return np.nanmean(np.stack(arrs), axis=0) if arrs else None


def item_sets(task, cells):
    spec = config.TASKS[task]
    home, b = spec["home"], spec["range_b"]
    sets = {
        "G1": [k for k in cells if k[0] == home and (k[1], k[2]) in b],
        "G2": [k for k in cells if k[0] == home and (k[1], k[2]) not in b],
        "G4": [k for k in cells if k[0] != home],
    }
    sets["gold"] = sets["G2"] + sets["G4"]
    return sets


def home_advantage(means, task):
    spec = config.TASKS[task]
    diffs = []
    for size, level in sorted(spec["range_b"]):
        hk = (spec["home"], size, level)
        for away in spec["generators"]:
            ak = (away, size, level)
            if away != spec["home"] and hk in means and ak in means:
                diffs.append(means[hk] - means[ak])
    return np.nanmean(np.stack(diffs), axis=0) if diffs else None


def interval(boot, level=95):
    lo = (100 - level) / 2
    return np.nanpercentile(boot, [lo, 100 - lo], axis=0)


def verdict(point, ci95, ci90, margin):
    """positive, negative, equivalent to zero, inconclusive; "n/a" when there is no estimate (no data)."""
    if np.isnan(np.concatenate([np.ravel(point), np.ravel(ci95), np.ravel(ci90)])).any():
        return "n/a"
    # bootstrap percentiles of accuracy differences are sums of floats: a bound that is exactly 0 can come out
    # as -3e-18, which must not count as below 0
    ci95, ci90 = np.round(ci95, 9), np.round(ci90, 9)
    if ci95[0] > 0:
        return "positive"
    if ci95[1] < 0:
        return "negative"
    if -margin <= ci90[0] and ci90[1] <= margin:
        return f"equivalent to zero (within +/-{margin * 100:.0f} pts)"
    return "inconclusive"


def wilson(k, n, z=Z95):
    """Wilson score interval for k of n (answers treated as independent: exact for 1 sample per item)."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def r_significance_lost(did_boot, slope_boot, grid=R_GRID):
    """Smallest r on the grid at which the 95% interval of DiD + r * slope reaches 0; inf if none does."""
    for r in grid:
        lo, hi = np.round(interval(did_boot + r * slope_boot), 9)
        if lo <= 0 <= hi:
            return float(r)
    return float("inf")


# ---------------------------------------------------------------- analysis per task and prompt version


def analyze_subset(sub, task, reps, rng, margin):
    models = sorted(sub["model"].unique())
    roles = {m: config.MODELS.get(m, {}).get("role", "?") for m in models}
    mats = cell_matrices(sub, models)
    point, boot = bootstrap_cell_means(mats, reps, rng)
    sets = item_sets(task, list(mats))
    out = {"sets": [], "ha": [], "did": [], "flips": []}

    set_point, set_boot = {}, {}
    for name, keys in sets.items():
        p, bt = set_mean(point, keys), set_mean(boot, keys)
        if p is None:
            continue
        set_point[name], set_boot[name] = p, bt
        ci = interval(bt)
        for j, m in enumerate(models):
            out["sets"].append(
                {
                    "model": m,
                    "role": roles[m],
                    "set": name,
                    "cells": len(keys),
                    "acc": p[j],
                    "ci_low": ci[0, j],
                    "ci_high": ci[1, j],
                }
            )

    ha_p, ha_b = home_advantage(point, task), home_advantage(boot, task)
    if ha_p is not None:
        ci = interval(ha_b)
        for j, m in enumerate(models):
            out["ha"].append(
                {
                    "model": m,
                    "role": roles[m],
                    "home_advantage": ha_p[j],
                    "ci_low": ci[0, j],
                    "ci_high": ci[1, j],
                }
            )
        for e in [j for j, m in enumerate(models) if roles[m] == "exposed"]:
            for o, m in enumerate(models):
                if o == e:
                    continue
                d_p, d_b = ha_p[e] - ha_p[o], ha_b[:, e] - ha_b[:, o]
                c95, c90 = interval(d_b, 95), interval(d_b, 90)
                out["did"].append(
                    {
                        "exposed": models[e],
                        "versus": m,
                        "versus_role": roles[m],
                        "did": d_p,
                        "ci95_low": c95[0],
                        "ci95_high": c95[1],
                        "ci90_low": c90[0],
                        "ci90_high": c90[1],
                        "verdict": verdict(d_p, c95, c90, margin),
                    }
                )

    if "G1" in set_point and "gold" in set_point:
        g1p, gdp, g1b, gdb = (
            set_point["G1"],
            set_point["gold"],
            set_boot["G1"],
            set_boot["gold"],
        )
        for a, b in itertools.combinations(range(len(models)), 2):
            swapped = np.sign(g1p[a] - g1p[b]) * np.sign(gdp[a] - gdp[b]) < 0
            boot_swap = np.nanmean(
                np.sign(g1b[:, a] - g1b[:, b]) * np.sign(gdb[:, a] - gdb[:, b]) < 0
            )
            out["flips"].append(
                {
                    "model_a": models[a],
                    "model_b": models[b],
                    "G1_a": g1p[a],
                    "G1_b": g1p[b],
                    "gold_a": gdp[a],
                    "gold_b": gdp[b],
                    "swapped": bool(swapped),
                    "swap_share_in_bootstrap": boot_swap,
                }
            )
    return out


def plot_task(cells, task, version, out_dir):
    sub = cells[(cells["task"] == task) & (cells["prompt_version"] == version)]
    if sub.empty:
        return None
    spec = config.TASKS[task]
    in_sizes = sorted({s for s, _ in spec["range_b"]})
    by_size = sub.groupby(["model", "home_away", "size"])["acc"].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, side in zip(axes, ["home", "away"]):
        part = by_size[by_size["home_away"] == side]
        for model, g in part.groupby("model"):
            ax.plot(
                g["size"],
                g["acc"],
                marker="o",
                label=f"{model} ({config.MODELS.get(model, {}).get('role', '?')})",
            )
        if in_sizes:
            ax.axvspan(
                min(in_sizes) - 0.5,
                max(in_sizes) + 0.5,
                color="grey",
                alpha=0.15,
                label="training range B",
            )
        gens = (
            spec["home"]
            if side == "home"
            else ", ".join(g for g in spec["generators"] if g != spec["home"])
        )
        ax.set_title(f"{side}: {gens}")
        ax.set_xlabel("board size" if task == "futoshiki" else "number count")
        ax.set_xticks(spec["sizes"])
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("accuracy")
    axes[1].legend(fontsize=8, loc="upper right")
    fig.suptitle(f"{task} - {version} prompt")
    fig.tight_layout()
    path = Path(out_dir) / f"plot_{task}_{version}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def subset_rng(seed):
    """One generator per (task, prompt version) analysis, from the same seed: the strict and lenient
    analyses of a subset have the same cells and items, so they draw identical resamples."""
    return np.random.default_rng(seed)


def sensitivity(df, results, reps, seed, margin):
    """Per model: boxed_only rate, and home advantage and DiD under correct (strict) and correct_lenient.

    Returns (rows per model, the full lenient DiD table)."""
    boxed = (
        df.assign(boxed=df["parse_status"].eq("boxed_only"))
        .groupby(["task", "prompt_version", "model"])["boxed"]
        .mean()
    )
    rows, did_rows = [], []
    for (task, version), sub in item_level(df, "correct_lenient").groupby(
        ["task", "prompt_version"]
    ):
        lenient = analyze_subset(sub, task, reps, subset_rng(seed), margin)
        did_rows += [
            {"task": task, "prompt_version": version, **r} for r in lenient["did"]
        ]
        strict = results[(task, version)]
        ha = {r["model"]: r for r in strict["ha"]}
        ha_l = {r["model"]: r for r in lenient["ha"]}
        did = {r["versus"]: r for r in strict["did"]}
        did_l = {r["versus"]: r for r in lenient["did"]}
        for model in sorted(sub["model"].unique()):
            row = {
                "task": task,
                "prompt_version": version,
                "model": model,
                "role": config.MODELS.get(model, {}).get("role", "?"),
                "boxed_only_rate": boxed.get((task, version, model), 0.0),
                "home_advantage": ha.get(model, {}).get("home_advantage", np.nan),
                "home_advantage_lenient": ha_l.get(model, {}).get(
                    "home_advantage", np.nan
                ),
                "ha_ci_low": ha.get(model, {}).get("ci_low", np.nan),
                "ha_ci_high": ha.get(model, {}).get("ci_high", np.nan),
                "ha_lenient_ci_low": ha_l.get(model, {}).get("ci_low", np.nan),
                "ha_lenient_ci_high": ha_l.get(model, {}).get("ci_high", np.nan),
                # DiD of the exposed model against this one (empty on the exposed model's own row)
                "did": did.get(model, {}).get("did", np.nan),
                "did_verdict": did.get(model, {}).get("verdict", ""),
                "did_lenient": did_l.get(model, {}).get("did", np.nan),
                "did_lenient_verdict": did_l.get(model, {}).get("verdict", ""),
            }
            rows.append(row)
    return rows, did_rows


TRUNCATION_VALUES = ["acc", "trunc", "unknown", "completed"]


def truncation_matrices(sub_answers, models):
    """(generator, size, level) -> {value: items x models}, with the rows of cell_matrices (every item of the cell,
    sorted by item_id). Values: acc (correct), trunc (truncated), unknown (truncated and not correct), completed
    (correct among answers that were not truncated; NaN where every sample of the item was truncated)."""
    t = (sub_answers["parse_status"] == "truncated").astype(float)
    d = sub_answers.assign(acc=sub_answers["correct"].astype(float), trunc=t,
                           unknown=t * (sub_answers["correct"] == 0), completed=sub_answers["correct"].where(t == 0))
    mats = {}
    for key, g in d.groupby(["generator", "size", "level"]):
        ids = sorted(g["item_id"].unique())
        mats[key] = {
            v: g.groupby(["item_id", "model"])[v].mean().unstack("model").reindex(index=ids, columns=models)
            .to_numpy(dtype=float)
            for v in TRUNCATION_VALUES
        }
    return mats


def truncation_subset(sub_answers, task, res, reps, rng, margin):
    """Truncation table rows for one (task, prompt version), and the truncation columns added to res["did"] rows.

    rng must be a fresh subset_rng(seed): the item draws then repeat the main analysis's draws exactly (same cells,
    same order, same item counts), which is checked against the main DiD intervals."""
    models = sorted(sub_answers["model"].unique())
    roles = {m: config.MODELS.get(m, {}).get("role", "?") for m in models}
    mats = truncation_matrices(sub_answers, models)
    point = {v: {} for v in TRUNCATION_VALUES}
    boot = {v: {} for v in TRUNCATION_VALUES}
    for key, by_value in mats.items():
        n = len(by_value["acc"])
        idx = rng.integers(0, n, size=(reps, n))
        for v, m in by_value.items():
            point[v][key] = np.nanmean(m, axis=0)
            boot[v][key] = np.nanmean(m[idx], axis=1)
    ha_p = {v: home_advantage(point[v], task) for v in TRUNCATION_VALUES}
    ha_b = {v: home_advantage(boot[v], task) for v in TRUNCATION_VALUES}

    rows = []
    inr = sub_answers[sub_answers["region"] == "in_range"]
    for j, m in enumerate(models):
        row = {"model": m, "role": roles[m]}
        for side in ("home", "away"):
            g = inr[(inr["model"] == m) & (inr["home_away"] == side)]
            k, n = int((g["parse_status"] == "truncated").sum()), len(g)
            lo, hi = wilson(k, n)
            row.update({f"{side}_answers": n, f"{side}_truncated": k, f"{side}_rate": k / n if n else np.nan,
                        f"{side}_ci_low": lo, f"{side}_ci_high": hi})
        if ha_p["trunc"] is not None:
            ci = interval(ha_b["trunc"][:, j])
            row.update({"trunc_gap": ha_p["trunc"][j], "trunc_gap_ci_low": ci[0], "trunc_gap_ci_high": ci[1]})
        rows.append(row)

    for r in res["did"]:
        e, o = models.index(r["exposed"]), models.index(r["versus"])
        a_b = ha_b["acc"][:, e] - ha_b["acc"][:, o]
        if not np.allclose(interval(a_b), [r["ci95_low"], r["ci95_high"]], equal_nan=True):
            raise RuntimeError("truncation checks did not repeat the main analysis's item draws")
        g_p, g_b = ha_p["trunc"][e] - ha_p["trunc"][o], ha_b["trunc"][:, e] - ha_b["trunc"][:, o]
        g_ci = interval(g_b)
        c_p, c_b = ha_p["completed"][e] - ha_p["completed"][o], ha_b["completed"][:, e] - ha_b["completed"][:, o]
        c95, c90 = interval(c_b, 95), interval(c_b, 90)
        slope_b = ha_b["unknown"][:, e] - ha_b["unknown"][:, o]
        lo, hi = np.round(g_ci, 9)
        r.update({
            "trunc_gap_diff": g_p,
            "trunc_gap_diff_ci_low": g_ci[0],
            "trunc_gap_diff_ci_high": g_ci[1],
            "truncation_sensitive": bool(lo > 0 or hi < 0),
            "did_completed": c_p,
            "did_completed_ci95_low": c95[0],
            "did_completed_ci95_high": c95[1],
            "did_completed_verdict": verdict(c_p, c95, c90, margin),
            "r_significance_lost": (r_significance_lost(a_b, slope_b)
                                    if r["verdict"] in ("positive", "negative") else np.nan),
        })
    return rows


def truncation_summary(trunc_results):
    lines = ["## Truncation", "", TRUNCATION_RULE, "",
             "Per model: in-range answers truncated on the home and away side (Wilson 95%), and the home minus away "
             "truncation gap (equal-weight over in-range cells, points, bootstrap 95%). A DiD is truncation-sensitive "
             "when the two models' gaps differ (the 95% interval of the difference excludes 0). Next to each DiD: the "
             "DiD over completed answers only (selects on finishing: a check, not a replacement) and the smallest "
             "common solve rate r of truncated answers at which a significant DiD's 95% interval reaches 0.", ""]
    for (task, version), (rows, did_rows) in trunc_results.items():
        lines.append(f"### {task}, {version} prompt")
        for r in rows:
            gap = (f"; gap {pct(r['trunc_gap'])} [{pct(r['trunc_gap_ci_low'])}, {pct(r['trunc_gap_ci_high'])}]"
                   if "trunc_gap" in r else "")
            lines.append(
                f"- {r['model']} ({r['role']}): home {r['home_truncated']}/{r['home_answers']} "
                f"({r['home_rate'] * 100:.1f}% [{r['home_ci_low'] * 100:.1f}, {r['home_ci_high'] * 100:.1f}]), "
                f"away {r['away_truncated']}/{r['away_answers']} "
                f"({r['away_rate'] * 100:.1f}% [{r['away_ci_low'] * 100:.1f}, {r['away_ci_high'] * 100:.1f}]){gap}"
            )
        for r in did_rows:
            lost = r["r_significance_lost"]
            lost = ("" if pd.isna(lost) else "; significance kept up to r = 1" if np.isinf(lost)
                    else f"; significance lost at r = {lost:.2f}")
            lines.append(
                f"- DiD {r['exposed']} vs {r['versus']}: truncation gap difference {pct(r['trunc_gap_diff'])} "
                f"[{pct(r['trunc_gap_diff_ci_low'])}, {pct(r['trunc_gap_diff_ci_high'])}]"
                f"{' -> truncation-sensitive' if r['truncation_sensitive'] else ''}; DiD {pct(r['did'])} "
                f"({r['verdict']}), completed only {pct(r['did_completed'])} [{pct(r['did_completed_ci95_low'])}, "
                f"{pct(r['did_completed_ci95_high'])}] ({r['did_completed_verdict']}){lost}"
            )
        lines.append("")
    return lines


def solution_groups(df):
    """Futoshiki item accuracies with a group: home "unique" (1 solution), home "multi" (2+) or "away"."""
    fut = df[df["task"] == "futoshiki"]
    keys = ["model", "generator", "home_away", "region", "size", "level", "prompt_version", "item_id"]
    it = (
        fut.groupby(keys, dropna=False)
        .agg(acc=("correct", "mean"), n_solutions=("n_solutions", "first"))
        .reset_index()
    )
    group = np.select(
        [it["home_away"] == "away", it["n_solutions"] == 1, it["n_solutions"] >= 2],
        ["away", "unique", "multi"],
        default="unknown",  # a home item without n_solutions: left out
    )
    return it.assign(group=group)


def solution_count_analysis(df, reps, seed, margin, min_items=MIN_ITEMS_PER_GROUP):
    """Rows for solution_counts.csv. Per prompt version and model:
      acc_unique, acc_multi   home accuracy per group, every home cell (eligible or not)
      ease                    acc_multi - acc_unique
      ha_unique, ha_multi     home group accuracy - away accuracy, same size and level
      did_unique, did_multi   exposed model's ha_<group> minus each other model's
    ease, ha_* and did_* are given per eligible cell and pooled (mean over eligible cells).
    """
    it = solution_groups(df)
    rows = []
    for version, sub in it.groupby("prompt_version"):
        models = sorted(sub["model"].unique())
        roles = {m: config.MODELS.get(m, {}).get("role", "?") for m in models}
        mats = {}
        for key, g in sub[sub["group"] != "unknown"].groupby(["group", "size", "level"]):
            wide = g.pivot_table(index="item_id", columns="model", values="acc", aggfunc="mean")
            mats[key] = wide.reindex(columns=models).to_numpy(dtype=float)
        point, boot = bootstrap_cell_means(mats, reps, subset_rng(seed))
        n = {k: len(m) for k, m in mats.items()}
        cells = sorted({(s, l) for g, s, l in mats if g != "away"})
        eligible = [
            c for c in cells
            if n.get(("unique", *c), 0) >= min_items
            and n.get(("multi", *c), 0) >= min_items
            and ("away", *c) in mats
        ]

        def base(cell):
            if cell == "pooled":
                return {"size": "pooled", "level": "pooled", "region": "",
                        "n_unique": sum(n[("unique", *c)] for c in eligible),
                        "n_multi": sum(n[("multi", *c)] for c in eligible),
                        "n_away": sum(n[("away", *c)] for c in eligible), "eligible": True}
            return {"size": cell[0], "level": cell[1],
                    "region": items_region("futoshiki", *cell),
                    "n_unique": n.get(("unique", *cell), 0), "n_multi": n.get(("multi", *cell), 0),
                    "n_away": n.get(("away", *cell), 0), "eligible": cell in eligible}

        def emit(analysis, cell, p, b, pairs):
            ci95, ci90 = interval(b, 95), interval(b, 90)
            for label, j, versus in pairs:
                row = {"prompt_version": version, "analysis": analysis, "model": label,
                       "role": roles[label], "versus": versus, **base(cell),
                       "estimate": p[j], "ci_low": ci95[0, j], "ci_high": ci95[1, j], "verdict": ""}
                if versus:
                    row["verdict"] = verdict(p[j], ci95[:, j], ci90[:, j], margin)
                rows.append(row)

        own = [(m, j, "") for j, m in enumerate(models)]
        for c in cells:
            for g in ("unique", "multi"):
                if (g, *c) in mats:
                    emit(f"acc_{g}", c, point[(g, *c)], boot[(g, *c)], own)

        def quantities(means):
            q = {}
            for c in eligible:
                u, m, a = means[("unique", *c)], means[("multi", *c)], means[("away", *c)]
                q[c] = {"ease": m - u, "ha_unique": u - a, "ha_multi": m - a}
            if eligible:
                q["pooled"] = {k: np.mean(np.stack([q[c][k] for c in eligible]), axis=0)
                               for k in ("ease", "ha_unique", "ha_multi")}
            return q

        qp, qb = quantities(point), quantities(boot)
        exposed = [j for j, m in enumerate(models) if roles[m] == "exposed"]
        for c in qp:
            for k in ("ease", "ha_unique", "ha_multi"):
                emit(k, c, qp[c][k], qb[c][k], own)
            for g in ("unique", "multi"):
                hp, hb = qp[c][f"ha_{g}"], qb[c][f"ha_{g}"]
                for e in exposed:
                    others = [o for o in range(len(models)) if o != e]
                    dp = np.array([hp[e] - hp[o] for o in others])
                    db = np.stack([hb[:, e] - hb[:, o] for o in others], axis=1)
                    emit(f"did_{g}", c, dp, db,
                         [(models[e], i, models[o]) for i, o in enumerate(others)])
    return rows


def items_region(task, size, level):
    return "in_range" if (size, level) in config.TASKS[task]["range_b"] else "beyond_range"


def pct(x):
    return f"{x * 100:+.1f}" if pd.notna(x) else "n/a"


def write_summary(results, path, sens_rows=(), sol_rows=(), trunc_results=None):
    lines = ["# Exp 1 summary (generated by analyze.py)", ""]
    for (task, version), res in results.items():
        lines.append(f"## {task}, {version} prompt")
        if not config.TASKS[task]["range_b_confirmed"]:
            lines.append(
                "_Training range B is not confirmed yet (docs/lookups.md); G1/G2 split is provisional._"
            )
        lines.append("")
        if res["ha"]:
            lines.append(
                "Home advantage (home minus away accuracy inside range B, points, 95% CI):"
            )
            for r in res["ha"]:
                lines.append(
                    f"- {r['model']} ({r['role']}): {pct(r['home_advantage'])} [{pct(r['ci_low'])}, {pct(r['ci_high'])}]"
                )
            lines.append("")
        if res["did"]:
            lines.append("Difference in differences (exposed minus comparison):")
            for r in res["did"]:
                lines.append(
                    f"- {r['exposed']} vs {r['versus']} ({r['versus_role']}): {pct(r['did'])} "
                    f"[{pct(r['ci95_low'])}, {pct(r['ci95_high'])}] -> {r['verdict']}"
                    + (" (truncation-sensitive: see Truncation)" if r.get("truncation_sensitive") else "")
                )
            lines.append("")
        swaps = [r for r in res["flips"] if r["swapped"]]
        lines.append(
            f"Ranking swaps between G1 and gold: {len(swaps)} of {len(res['flips'])} pairs"
        )
        for r in swaps:
            lines.append(
                f"- {r['model_a']} vs {r['model_b']} (swapped in {r['swap_share_in_bootstrap'] * 100:.0f}% of bootstrap reps)"
            )
        lines.append("")
    if sens_rows:
        lines.append("## Sensitivity: answers given only as \\boxed{} also count")
        lines.append("")
        lines.append(
            "Main results above use `correct`. Home advantage and DiD vs the exposed model, strict -> lenient:"
        )
        for r in sens_rows:
            did = (
                f"; DiD {pct(r['did'])} -> {pct(r['did_lenient'])} ({r['did_lenient_verdict']})"
                if r["did_lenient_verdict"]
                else ""
            )
            lines.append(
                f"- {r['task']}, {r['prompt_version']}, {r['model']} ({r['role']}): "
                f"boxed_only {r['boxed_only_rate'] * 100:.1f}%, home advantage "
                f"{pct(r['home_advantage'])} -> {pct(r['home_advantage_lenient'])}{did}"
            )
        lines.append("")
    if len(sol_rows):
        lines += solution_summary(sol_rows)
    if trunc_results:
        lines += truncation_summary(trunc_results)
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def solution_summary(sol_rows):
    """A short secondary section: which cells qualify, the ease check and home advantage / DiD by group."""
    sol = pd.DataFrame(sol_rows)
    lines = [
        "## Futoshiki by solution count (secondary check, not a headline)",
        "",
        "Association only: home puzzles with 1 and with 2+ solutions may also differ in givens and inequalities, "
        "so a gap between them is not caused by the solution count alone.",
        "",
    ]
    for version, v in sol.groupby("prompt_version"):
        cells = v[v["size"] != "pooled"].drop_duplicates(["size", "level"])
        ok = cells[cells["eligible"]]
        out = cells[~cells["eligible"]]
        lines.append(f"### {version} prompt")
        regions = sorted(set(ok["region"]))
        if len(regions) > 1:
            lines.append(
                "Pooled lines average the eligible cells, which mix in-range ("
                + ", ".join(f"({r.size},{r.level})" for r in ok.itertuples() if r.region == "in_range")
                + ") and beyond-range ("
                + ", ".join(f"({r.size},{r.level})" for r in ok.itertuples() if r.region == "beyond_range")
                + ") cells; the per-cell rows in solution_counts.csv keep them apart."
            )
        lines.append(
            "Cells with at least "
            f"{MIN_ITEMS_PER_GROUP} home items with 1 and with 2+ solutions: "
            + (", ".join(f"({r.size},{r.level}) {r.n_unique}/{r.n_multi}" for r in ok.itertuples()) or "none")
            + ". Excluded: "
            + (", ".join(f"({r.size},{r.level}) {r.n_unique}/{r.n_multi}" for r in out.itertuples()) or "none")
            + "."
        )
        pooled = v[v["size"] == "pooled"]
        for model, g in pooled[pooled["versus"] == ""].groupby("model", sort=True):
            get = {r.analysis: r for r in g.itertuples()}
            lines.append(
                f"- {model} ({get['ease'].role}): multi minus unique {pct(get['ease'].estimate)} "
                f"[{pct(get['ease'].ci_low)}, {pct(get['ease'].ci_high)}]; home advantage unique "
                f"{pct(get['ha_unique'].estimate)}, multi {pct(get['ha_multi'].estimate)}"
            )
        for r in pooled[pooled["versus"] != ""].itertuples():
            lines.append(
                f"- DiD {r.analysis.split('_')[1]}: {r.model} vs {r.versus}: {pct(r.estimate)} "
                f"[{pct(r.ci_low)}, {pct(r.ci_high)}] -> {r.verdict}"
            )
        lines.append("")
    return lines


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--scores", default=config.RESULTS_DIR / "scores.csv")
    ap.add_argument("--out-dir", default=config.RESULTS_DIR)
    ap.add_argument("--reps", type=int, default=config.BOOTSTRAP_REPS)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.scores)
    items_df = item_level(df)
    cells = cell_table(items_df)
    cells.to_csv(out_dir / "accuracy_by_cell.csv", index=False)

    status = (
        df.groupby(["model", "task", "generator", "size", "level", "prompt_version"])[
            "parse_status"
        ]
        .value_counts(normalize=True)
        .unstack(fill_value=0)
        .reset_index()
    )
    status.to_csv(out_dir / "parse_status.csv", index=False)

    results, tables = {}, {"sets": [], "ha": [], "did": [], "flips": []}
    trunc_results, trunc_rows = {}, []
    for (task, version), sub in items_df.groupby(["task", "prompt_version"]):
        res = analyze_subset(
            sub, task, args.reps, subset_rng(args.seed), config.EQUIVALENCE_MARGIN
        )
        results[(task, version)] = res
        # EVAL-10: adds truncation columns to res["did"] rows before the tables are built
        answers = df[(df["task"] == task) & (df["prompt_version"] == version)]
        rows = truncation_subset(answers, task, res, args.reps, subset_rng(args.seed), config.EQUIVALENCE_MARGIN)
        trunc_results[(task, version)] = (rows, res["did"])
        trunc_rows += [{"task": task, "prompt_version": version, **r} for r in rows]
        for name, rows in res.items():
            tables[name] += [
                {"task": task, "prompt_version": version, **r} for r in rows
            ]
        plot_task(cells, task, version, out_dir)

    for name, file in [
        ("sets", "item_sets.csv"),
        ("ha", "home_advantage.csv"),
        ("did", "did.csv"),
        ("flips", "ranking_flips.csv"),
    ]:
        pd.DataFrame(tables[name]).to_csv(out_dir / file, index=False)
    pd.DataFrame(trunc_rows).to_csv(out_dir / "truncation.csv", index=False)
    sens_rows = []
    if "correct_lenient" in df.columns:  # scores.csv files from before EVAL-2 lack it
        sens_rows, sens_did = sensitivity(
            df, results, args.reps, args.seed, config.EQUIVALENCE_MARGIN
        )
        pd.DataFrame(sens_rows).to_csv(out_dir / "sensitivity.csv", index=False)
        pd.DataFrame(sens_did).to_csv(out_dir / "sensitivity_did.csv", index=False)
    sol_rows = []
    if "n_solutions" in df.columns and (df["task"] == "futoshiki").any():
        sol_rows = solution_count_analysis(
            df, args.reps, args.seed, config.EQUIVALENCE_MARGIN
        )
        pd.DataFrame(sol_rows).to_csv(out_dir / "solution_counts.csv", index=False)
    write_summary(results, out_dir / "exp1_summary.md", sens_rows, sol_rows, trunc_results)
    print((out_dir / "exp1_summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
