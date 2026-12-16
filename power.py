"""Power and design planning for the final Exp 1 runs (EVAL-7): how many puzzles and samples per cell.

    python power.py        # reads results/scores_pilot.csv and did.csv, writes results/power_*.csv

The headline test is the difference in differences (DiD): the exposed model's home advantage minus a
comparison model's, where home advantage is the mean over in-range cells of (home cell - away cell) and the
95% interval comes from the paired cluster bootstrap in analyze.py. This file gives its standard error in
closed form, so a design can be costed before any item file exists:

  item accuracy a_i  = mean of k samples of an item whose solve rate is p_i
  Var(a_i)           = p(1-p) * (rho + (1-rho)/k)        p = cell accuracy, rho = share of the variance that
                                                           is between items (rho = 1: every sample of an item
                                                           agrees, so extra samples add nothing)
  Var(cell mean)     = Var(a_i) / n                      n = puzzles per cell
  Var(HA)            = sum over the C in-range cells of (Var(home) + Var(away)) / C^2
  Var(DiD)           = Var(HA_exposed) + Var(HA_comparison)   (no credit taken for pairing: conservative)
  detectable effect  = (z_0.975 + z_power) * SE(DiD)      two-sided 5%, power 80%: 2.80 SE

simulate_power() checks the formula against the bootstrap actually used (analyze.bootstrap_cell_means and
analyze.home_advantage) on simulated data with a planted DiD.
"""

import argparse
import json
import math
from statistics import NormalDist
from pathlib import Path

import numpy as np
import pandas as pd

import analyze
import config

Z95, Z90, Z80 = 1.959964, 1.644854, 0.841621


def item_variance(p, k, rho):
    """Variance of one item's accuracy (mean of k samples) in a cell with accuracy p."""
    return p * (1 - p) * (rho + (1 - rho) / k)


def se_home_advantage(p_home, p_away, n, k, rho):
    """p_home, p_away: accuracies of the C in-range cells (sequences of equal length)."""
    c = len(p_home)
    v = sum(item_variance(h, k, rho) + item_variance(a, k, rho) for h, a in zip(p_home, p_away)) / n
    return math.sqrt(v) / c


def se_did(exposed, comparison, n, k, rho, k_comparison=None):
    """exposed, comparison: (p_home cells, p_away cells); k_comparison defaults to k."""
    kc = k if k_comparison is None else k_comparison
    return math.hypot(se_home_advantage(*exposed, n, k, rho), se_home_advantage(*comparison, n, kc, rho))


def detectable(se, power=0.80):
    """Smallest true DiD detected with this power by a two-sided 5% test."""
    return (Z95 + {0.80: Z80}.get(power, 0.0)) * se


def puzzles_for_equivalence(margin, exposed, comparison, k, rho, power=0.80, k_comparison=None):
    """Puzzles per cell so that, when the true DiD is 0, the whole 90% interval lies inside +/-margin with this
    power (analyze.verdict's "equivalent to zero"). Both bounds must hold, so each side gets (1 + power) / 2;
    the two failures barely overlap, so this is close to exact (normal approximation)."""
    se1 = se_did(exposed, comparison, 1, k, rho, k_comparison)
    z_side = NormalDist().inv_cdf((1 + power) / 2)
    return math.ceil(((Z90 + z_side) * se1 / margin) ** 2)


def puzzles_needed(delta, exposed, comparison, k, rho, power=0.80, k_comparison=None):
    """Puzzles per cell so that a DiD of delta is detected with this power (se_did scales as 1/sqrt(n))."""
    se1 = se_did(exposed, comparison, 1, k, rho, k_comparison)
    return math.ceil(((Z95 + Z80) * se1 / delta) ** 2)


# ---------------------------------------------------------------- simulation check against the real bootstrap


def _beta_rates(rng, p, rho, n):
    """n item solve rates with mean p and between-item share rho (Beta distribution)."""
    if rho >= 1:
        return (rng.random(n) < p).astype(float)
    if rho <= 0 or p in (0, 1):
        return np.full(n, p)
    s = 1 / rho - 1
    return rng.beta(p * s, (1 - p) * s, n)


def simulate_power(exposed, comparison, n, k, rho, sims=200, reps=400, seed=0, k_comparison=None, margin=None):
    """Share of simulated studies whose bootstrap DiD interval excludes zero, and the mean bootstrap SE; with
    margin, also the share whose 90% interval lies inside +/-margin (the "equivalent to zero" verdict).

    Builds Futoshiki-like cells (home generator x in-range cells), answers each item k times per model and
    runs the same bootstrap as analyze.py on items x models matrices.
    """
    spec = config.TASKS["futoshiki"]
    cells = sorted(spec["range_b"])
    away = [g for g in spec["generators"] if g != spec["home"]][0]
    rng = np.random.default_rng(seed)
    hits, equiv, ses = 0, 0, []
    for _ in range(sims):
        mats = {}
        for side, gen in ((0, spec["home"]), (1, away)):
            for j, (size, level) in enumerate(cells):
                cols = []
                for model, km in ((exposed, k), (comparison, k if k_comparison is None else k_comparison)):
                    rates = _beta_rates(rng, model[side][j], rho, n)
                    cols.append(rng.binomial(km, rates) / km)
                mats[(gen, size, level)] = np.column_stack(cols)
        point, boot = analyze.bootstrap_cell_means(mats, reps, rng)
        hb = analyze.home_advantage(boot, "futoshiki")
        did_boot = hb[:, 0] - hb[:, 1]
        lo, hi = np.percentile(did_boot, [2.5, 97.5])
        hits += lo > 0 or hi < 0
        if margin is not None:
            lo90, hi90 = np.percentile(did_boot, [5, 95])
            equiv += -margin <= lo90 and hi90 <= margin
        ses.append(did_boot.std())
    if margin is not None:
        return hits / sims, float(np.mean(ses)), equiv / sims
    return hits / sims, float(np.mean(ses))


# ---------------------------------------------------------------- design and cost

GPU_DOLLARS_PER_HOUR = 2.2  # L40S including CPU and memory (MODAL_PLAN.md, top)
# Not measured yet: MODAL_PLAN section 3's estimate for R1-Distill ($9-13 per 1,600 Futoshiki answers), upper end
ESTIMATED_SECONDS_PER_ANSWER = {("r1-distill-qwen-7b", "futoshiki"): 13.0 / 1600 / GPU_DOLLARS_PER_HOUR * 3600}
SHARED_PROMPT_SAVING = 1.3  # MODAL_PLAN section 6: k samples in one request assumed 1.3x cheaper (unmeasured)


def measured_seconds_per_answer(responses_dir):
    """{(model, task): GPU seconds per answer} from each model's run_log.jsonl (generation time only)."""
    out = {}
    for log in sorted(Path(responses_dir).glob("*/run_log.jsonl")):
        tot = {}
        for line in log.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "_smoke" in r["item_file"] or not r.get("items"):
                continue
            task = r["item_file"].split("_")[0]
            sec, ans = tot.get(task, (0.0, 0))
            tot[task] = (sec + r["seconds"], ans + r["items"] * r.get("samples", 1))
        for task, (sec, ans) in tot.items():
            out[(log.parent.name, task)] = sec / ans
    return out


def design_cost(n, cells, k_by_model, seconds, task, prompts=2, generators=2, shared_prompt=False):
    """Dollars of generation time for n puzzles per cell in `cells` cells, k samples per model.

    seconds: {(model, task): seconds per answer}. Container start-up and model loading are not included.
    """
    out = {}
    for model, k in k_by_model.items():
        sec = seconds.get((model, task), ESTIMATED_SECONDS_PER_ANSWER.get((model, task)))
        answers = n * cells * generators * prompts * k
        factor = SHARED_PROMPT_SAVING if shared_prompt and k > 1 else 1.0
        out[model] = answers * sec / factor * GPU_DOLLARS_PER_HOUR / 3600
    return out


def zero_cell_bound(n, level=0.95):
    """Exact one-sided upper bound on a cell's accuracy after 0 successes in n puzzles (1 - (1 - level)^(1/n)).

    The bootstrap gives such a cell no spread at all. The proposed rule withholds "equivalent to zero" when
    this bound exceeds the margin; the same holds for n out of n successes. At a 3-point margin it binds below
    99 puzzles per cell.

    One cell has weight 1/C in a home advantage (C = 2 in-range cells), so for a single zero cell the rule is
    about twice as strict as needed (bound / C would bind below 49). It is kept per cell because zero cells
    line up: when all C in-range cells of one side are zero, as in most pilot Futoshiki groups, the hidden
    home advantage reaches the full bound, and the per-cell bounds are not simultaneous.
    """
    return 1 - (1 - level) ** (1 / n)


def comparison_cells(stats, model, task="futoshiki", prompt=None):
    """Pilot accuracy of a model in the in-range cells: (home cells, away cells), for one prompt version or
    averaged over both."""
    spec = config.TASKS[task]
    s = stats[(stats.model == model) & (stats.task == task)]
    if prompt is not None:
        s = s[s.prompt_version == prompt]
    home, away = [], []
    for size, level in sorted(spec["range_b"]):
        c = s[(s["size"] == size) & (s["level"] == level)]
        home.append(c[c.home_away == "home"].acc.mean())
        away.append(c[c.home_away == "away"].acc.mean())
    return tuple(home), tuple(away)


def plant_away(home, gap):
    """Away accuracies per cell giving the exposed model an equal-weight home advantage of exactly `gap`.

    The home advantage is the mean over in-range cells of (home - away), as analyze.home_advantage defines it.
    Since every away accuracy is >= 0, it is at most mean(home): a gap above that is not possible at these home
    accuracies, and None is returned. Otherwise the same shift s is taken off every cell, and a cell whose home
    accuracy is below s gets away 0 (its whole accuracy counts), with s raised so the mean still equals `gap`.
    """
    home = tuple(float(h) for h in home)
    if gap > float(np.mean(home)) + 1e-12:
        return None
    if gap <= 0:
        away = tuple(h - gap for h in home)
        return away if max(away) <= 1 else None
    lo, hi = 0.0, max(home)
    for _ in range(100):  # mean(min(h, s)) rises with s from 0 to mean(home): bisect for gap
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if np.mean([min(h, mid) for h in home]) < gap else (lo, mid)
    return tuple(max(0.0, h - hi) for h in home)


def scenario_table(comparison, exposed_home=(0.10, 0.20, 0.40), rhos=(0.3, 0.6, 1.0), ks=(1, 2, 4),
                   deltas=(0.10, 0.20), k_comparison=1, n_ref=150):
    """Puzzles per cell needed per (exposed accuracy, rho, k, delta), with the comparison model at its pilot rates.

    The exposed model's home accuracy is the scenario; its away accuracy is what a true DiD of delta implies
    (plant_away). `needed_home_did<D>` is the home accuracy a DiD of D requires: D plus the comparison's home
    advantage (equal-weight mean over in-range cells). Below it the DiD is not possible at that scenario
    accuracy, and n is left empty. `mde_at_ref` is the detectable DiD at n_ref puzzles per cell when the
    exposed model has no home advantage (away = home).
    """
    c = len(comparison[0])
    ha_comp = (sum(comparison[0]) - sum(comparison[1])) / c
    rows = []
    for pe in exposed_home:
        null = ((pe,) * c, (pe,) * c)
        for rho in rhos:
            for k in ks:
                row = {"exposed_home_acc": pe, "rho": rho, "k_exposed": k, "k_comparison": k_comparison,
                       "mde_at_ref": detectable(se_did(null, comparison, n_ref, k, rho, k_comparison))}
                for delta in deltas:
                    tag = round(delta * 100)
                    away = plant_away((pe,) * c, delta + ha_comp)
                    row[f"needed_home_did{tag}"] = delta + ha_comp
                    row[f"n_did{tag}"] = (puzzles_needed(delta, ((pe,) * c, away), comparison, k, rho,
                                                         k_comparison=k_comparison) if away else None)
                rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- pilot statistics


def wilson(k, n, z=Z95):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def cell_stats(scores):
    """Per model x prompt x generator x cell: items, samples per item, solved count, accuracy, Wilson 95%."""
    it = analyze.item_level(scores)
    k = scores.groupby(["model", "prompt_version", "item_id"]).size().rename("k").reset_index()
    it = it.merge(k, on=["model", "prompt_version", "item_id"])
    g = it.groupby(["model", "role", "task", "generator", "home_away", "region", "size", "level",
                    "prompt_version"], dropna=False)
    out = g.agg(n_items=("acc", "size"), samples=("k", "max"), acc=("acc", "mean"),
                solved=("acc", lambda s: float((s * it.loc[s.index, "k"]).sum()))).reset_index()
    ci = [wilson(r.solved, r.n_items * r.samples) for r in out.itertuples()]
    out["ci_low"], out["ci_high"] = [c[0] for c in ci], [c[1] for c in ci]
    return out


def measured_design(stats, did, task, ns=(50, 100, 150, 200, 300), deltas=(0.10, 0.20)):
    """Per prompt version and comparison model, from the measured pilot accuracies (k = 1, rho irrelevant):

    - se_pilot: the formula's SE at the pilot's puzzles per cell, next to did.csv's bootstrap 95% half-width / 1.96
    - mde_n<N>: detectable DiD at N puzzles per cell (power 80%, two-sided 5%), at the measured accuracies
    - needed_home_did<D>: the exposed model's in-range home accuracy (equal-weight mean) that a DiD of D needs:
      D plus the comparison's measured home advantage. exposed_home_ci_high is the Wilson 95% upper bound of
      the measured value, so a needed accuracy below it is still inside the pilot's uncertainty.
    - n_did<D>: puzzles per cell for a true DiD of D, with the exposed model's home accuracy as measured and its
      away accuracy what that DiD implies (plant_away); empty when the measured home accuracy is below
      needed_home_did<D> (not possible at the pilot's point estimates)
    - n_equiv: puzzles per cell to call the DiD "equivalent to zero" (config.EQUIVALENCE_MARGIN) with power 80%
      when it is truly 0, at the measured accuracies
    """
    s = stats[stats.task == task]
    exposed = s[s.role == "exposed"].model.unique()
    if len(exposed) != 1:
        return []
    exposed = exposed[0]
    rows = []
    for prompt in sorted(s.prompt_version.unique()):
        e = comparison_cells(stats, exposed, task, prompt)
        n_pilot = int(s[(s.prompt_version == prompt) & (s.region == "in_range")].n_items.min())
        for model in sorted(m for m in s.model.unique() if m != exposed):
            c = comparison_cells(stats, model, task, prompt)
            ha = lambda m: (sum(m[0]) - sum(m[1])) / len(m[0])
            row = {"task": task, "prompt_version": prompt, "exposed": exposed, "versus": model,
                   "exposed_home": round(float(np.mean(e[0])), 3), "exposed_away": round(float(np.mean(e[1])), 3),
                   "versus_home": round(float(np.mean(c[0])), 3), "versus_away": round(float(np.mean(c[1])), 3),
                   "exposed_home_ci_high": round(wilson(round(float(np.mean(e[0])) * n_pilot * len(e[0])),
                                                        n_pilot * len(e[0]))[1], 3),
                   "did_pilot": round(ha(e) - ha(c), 3), "n_pilot": n_pilot,
                   "se_pilot": se_did(e, c, n_pilot, 1, 1.0)}
            hit = did[(did.task == task) & (did.prompt_version == prompt) & (did.versus == model)]
            row["se_bootstrap"] = float((hit.ci95_high - hit.ci95_low).iloc[0] / (2 * Z95)) if len(hit) else None
            for n in ns:
                row[f"mde_n{n}"] = detectable(se_did(e, c, n, 1, 1.0))
            row["n_equiv"] = puzzles_for_equivalence(config.EQUIVALENCE_MARGIN, e, c, 1, 1.0)
            for delta in deltas:
                tag = round(delta * 100)
                away = plant_away(e[0], delta + ha(c))
                row[f"needed_home_did{tag}"] = round(delta + ha(c), 3)
                row[f"n_did{tag}"] = puzzles_needed(delta, (e[0], away), c, 1, 1.0) if away else None
            rows.append(row)
    return rows


# (label, puzzles per cell, cells: "all" or "in_range", samples per item)
DESIGNS = [
    ("config default: 150/cell, all cells, k=4", 150, "all", 4),
    ("in-range only, 150/cell, k=1", 150, "in_range", 1),
    ("in-range only, 300/cell, k=1", 300, "in_range", 1),
    ("in-range only, 600/cell, k=1", 600, "in_range", 1),
    ("in-range only, 900/cell, k=1", 900, "in_range", 1),
    ("all cells, 1,000/cell, k=1", 1000, "all", 1),
]


def design_options(stats, seconds, task, designs=DESIGNS):
    """Cost and detectable DiD (vs the parent, worse prompt) for each candidate final design of a task."""
    spec = config.TASKS[task]
    s = stats[stats.task == task]
    models = sorted(s.model.unique())
    exposed = s[s.role == "exposed"].model.unique()[0]
    parent = s[s.role == "parent"].model.unique()[0]
    pairs = [(comparison_cells(stats, exposed, task, pv), comparison_cells(stats, parent, task, pv))
             for pv in sorted(s.prompt_version.unique())]
    rows = []
    for label, n, which, k in designs:
        cells = len(spec["sizes"]) * len(spec["levels"]) if which == "all" else len(spec["range_b"])
        cost = design_cost(n, cells, {m: k for m in models}, seconds, task)
        row = {"task": task, "design": label, "n_per_cell": n, "cells": cells, "k": k,
               "answers_per_model": n * cells * 2 * 2 * k, "models": len(models),
               "cost_total": sum(cost.values())}
        if k > 1:
            row["cost_total_shared_prompt"] = sum(design_cost(n, cells, {m: k for m in models}, seconds, task,
                                                              shared_prompt=True).values())
        for rho in (1.0, 0.3):
            row[f"mde_rho{rho:g}"] = max(detectable(se_did(e, c, n, k, rho)) for e, c in pairs)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", default=config.RESULTS_DIR / "scores_pilot.csv")
    ap.add_argument("--did", default=config.RESULTS_DIR / "did.csv", help="analyze.py's did.csv, for the SE check")
    ap.add_argument("--responses-dir", default=config.RESPONSES_DIR, help="for run_log.jsonl GPU seconds")
    ap.add_argument("--out-dir", default=config.RESULTS_DIR)
    args = ap.parse_args()
    stats = cell_stats(pd.read_csv(args.scores))
    did = pd.read_csv(args.did)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats.to_csv(out / "power_cells.csv", index=False)
    design = pd.DataFrame([r for task in sorted(stats.task.unique()) for r in measured_design(stats, did, task)])
    design.to_csv(out / "power_design.csv", index=False)
    scen = []
    for task in sorted(stats.task.unique()):
        parent = stats[(stats.task == task) & (stats.role == "parent")].model.unique()
        if len(parent) == 1:
            t = scenario_table(comparison_cells(stats, parent[0], task))
            t.insert(0, "versus", parent[0])
            t.insert(0, "task", task)
            scen.append(t)
    scen = pd.concat(scen) if scen else pd.DataFrame()
    scen.to_csv(out / "power_scenarios.csv", index=False)
    seconds = measured_seconds_per_answer(args.responses_dir)
    options = pd.DataFrame([r for task in sorted(stats.task.unique()) for r in design_options(stats, seconds, task)])
    options.to_csv(out / "power_options.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(design.round(3).to_string(index=False))
    print()
    print(scen.round(3).to_string(index=False))
    print()
    print("GPU seconds per answer (run logs):", {f"{m}/{t}": round(v, 3) for (m, t), v in seconds.items()})
    print(options.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
