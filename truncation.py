"""Truncation bias analysis (EVAL-9): does cutting answers at the token limit bias home advantage and DiD?

    python truncation.py      # pilot and -4k diagnostic, separately; tables in results/truncation/

A truncated answer (parse_status "truncated": the model hit the token limit) scores 0 unless a complete answer
block came before the cut (docs/CONTRACTS.md section 3). Treating it as wrong is a choice. This script compares
three treatments, each with the paired item bootstrap of analyze.py, over the in-range cells:

  (a) as scored             truncated = incorrect (the main analysis)
  (b) bounds                truncated answers unknown: low = all wrong (= a), high = all right (Manski-style);
                            the 95% interval of the bounds runs from the 2.5% point of the low end to the 97.5%
                            point of the high end
  (c) completed only        truncated answers dropped (conditions on finishing, so it selects outcomes)
  (d) 4x budget             pilot only, when the -4k run exists: each truncated answer takes the -4k outcome
                            on the same item, prompt and sample (0 if it was truncated again)

and a one-parameter sensitivity: if every unknown answer were right with probability r, the DiD is exactly
DiD(a) + r * (home minus away unknown gap of the exposed model - that of the comparison), so r* = the rate that
brings it to 0
(r* outside [0, 1]: no common rate removes the DiD).

Also: truncation rates with Wilson intervals, the home minus away truncation gap (equal-weight over in-range
cells, as the home advantage), truncation against item properties, and, when both runs exist, what the -4k
diagnostic made of the answers the pilot truncated (`budget_followup.csv`).
"""

import argparse
import itertools
import json
import math
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

import analyze
import config
import items as items_mod

Z95 = 1.959964
SUFFIX_4K = "-4k"


# ---------------------------------------------------------------- loading and item properties


def countdown_derivations(numbers, target, limit=4):
    """Number of ways to reach target exactly by repeatedly combining two numbers with + - * / (all numbers used).

    Counts derivation sequences (orders and operand pairs), a proxy for how many solutions an item has; exact
    rational arithmetic, division by zero skipped. None above `limit` numbers (the count grows too fast).
    """
    if len(numbers) > limit:
        return None
    target = Fraction(target)

    def count(vals):
        if len(vals) == 1:
            return int(vals[0] == target)
        total = 0
        for i, j in itertools.combinations(range(len(vals)), 2):
            a, b = vals[i], vals[j]
            rest = [v for k, v in enumerate(vals) if k not in (i, j)]
            results = [a + b, a * b, a - b, b - a]
            if b != 0:
                results.append(a / b)
            if a != 0:
                results.append(b / a)
            for r in results:
                total += count(rest + [r])
        return total

    return count([Fraction(x) for x in numbers])


def countdown_distinct_solutions(numbers, target, limit=4):
    """Number of distinct expressions reaching target with all numbers used once, counted modulo commutativity and
    associativity of + and * (so (a+b)+c, a+(b+c) and c+(b+a) are one solution); - and / stay binary.

    None above `limit` numbers. Unlike countdown_derivations, the order of steps does not multiply the count.
    """
    if len(numbers) > limit:
        return None
    target = Fraction(target)

    def node(op, a, b):
        if op in "+*":  # flatten and sort: commutative and associative
            parts = []
            for x in (a, b):
                parts.extend(x[1] if x[0] == op else (x,))
            return (op, tuple(sorted(parts, key=repr)))
        return (op, (a, b))

    found = set()

    def walk(vals):
        if len(vals) == 1:
            if vals[0][0] == target:
                found.add(vals[0][1])
            return
        for i, j in itertools.combinations(range(len(vals)), 2):
            (va, fa), (vb, fb) = vals[i], vals[j]
            rest = [v for k, v in enumerate(vals) if k not in (i, j)]
            options = [(va + vb, node("+", fa, fb)), (va * vb, node("*", fa, fb)),
                       (va - vb, node("-", fa, fb)), (vb - va, node("-", fb, fa))]
            if vb != 0:
                options.append((va / vb, node("/", fa, fb)))
            if va != 0:
                options.append((vb / va, node("/", fb, fa)))
            for v in options:
                walk(rest + [v])

    walk([(Fraction(x), ("n", Fraction(x))) for x in numbers])
    return len(found)


LOOP_WINDOW = (200, 160)  # the 40 characters that end 160 characters before the end of the text
LOOP_MIN_REPEATS = 5


def is_loop(text, window=LOOP_WINDOW, min_repeats=LOOP_MIN_REPEATS):
    """A repetition loop: the 40-character passage just before the last 160 characters occurs min_repeats or more
    times in the whole text. A blank passage, or a text shorter than the window, is not a loop."""
    if len(text) < window[0]:
        return False
    chunk = text[-window[0]:-window[1]]
    return bool(chunk.strip()) and text.count(chunk) >= min_repeats


def loop_counts(responses_dir, models, task="countdown"):
    """Per model and response file: truncated answers (finish reason "length") and how many of them loop."""
    rows = []
    for model in models:
        for f in sorted(Path(responses_dir, model).glob(f"{task}_*.jsonl")):
            n = loops = 0
            for line in f.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("finish_reason") == "length":
                    n += 1
                    loops += is_loop(r["text"])
            rows.append({"model": model, "file": f.name, "truncated": n, "loops": loops})
    return pd.DataFrame(rows, columns=["model", "file", "truncated", "loops"])


def item_properties(item_files, items_dir):
    """item_id -> target, numbers count, derivation count and distinct-solution count (Countdown); empty otherwise."""
    rows = []
    for name in sorted(set(item_files)):
        path = Path(items_dir) / name
        if not path.exists() or not name.startswith("countdown"):
            continue
        for it in items_mod.read_jsonl(path):
            pz = it["puzzle"]
            rows.append({"item_id": it["id"], "target": pz["target"], "n_numbers": len(pz["numbers"]),
                         "n_derivations": countdown_derivations(pz["numbers"], pz["target"]),
                         "n_distinct": countdown_distinct_solutions(pz["numbers"], pz["target"])})
    return pd.DataFrame(rows, columns=["item_id", "target", "n_numbers", "n_derivations", "n_distinct"])


def prepare(scores, props=None):
    """Adds the outcome columns used here: trunc, unknown (truncated and not scored correct), lo, hi, completed."""
    d = scores.copy()
    d["model"] = d["model"].str.replace(SUFFIX_4K, "", regex=False)  # roles are the same; runs are kept apart
    d["trunc"] = (d["parse_status"] == "truncated").astype(float)
    d["unknown"] = ((d["trunc"] == 1) & (d["correct"] == 0)).astype(float)
    d["lo"] = d["correct"].astype(float)
    d["hi"] = d["lo"] + d["unknown"]
    d["completed"] = d["correct"].where(d["trunc"] == 0)
    if props is not None and len(props):
        d = d.merge(props, on="item_id", how="left")
    return d


# ---------------------------------------------------------------- rates


def wilson(k, n, z=Z95):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def rates(d, by):
    g = d.groupby(by, dropna=False)
    out = g.agg(n=("trunc", "size"), truncated=("trunc", "sum"), correct=("correct", "sum")).reset_index()
    out["rate"] = out.truncated / out.n
    ci = [wilson(r.truncated, r.n) for r in out.itertuples()]
    out["ci_low"], out["ci_high"] = [c[0] for c in ci], [c[1] for c in ci]
    return out


# ---------------------------------------------------------------- joint paired bootstrap over several outcomes


def joint_matrices(sub, models, values):
    """{value: {(generator, size, level): items x models}}, every value with the same rows (all items of the cell)."""
    out = {v: {} for v in values}
    for key, g in sub.groupby(["generator", "size", "level"]):
        ids = sorted(g["item_id"].unique())
        for v in values:
            it = g.groupby(["item_id", "model"])[v].mean().unstack("model")  # NaN kept (no dropping of rows)
            out[v][key] = it.reindex(index=ids, columns=models).to_numpy(dtype=float)
    return out


def joint_bootstrap(mats, reps, rng):
    """Same item draws for every value, per cell: {value: (point dict, boot dict)}."""
    first = next(iter(mats.values()))
    point = {v: {} for v in mats}
    boot = {v: {} for v in mats}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns (no completed answers) give NaN
        for key in first:
            n = len(first[key])
            idx = rng.integers(0, n, size=(reps, n))
            for v, m in mats.items():
                point[v][key] = np.nanmean(m[key], axis=0)
                boot[v][key] = np.nanmean(m[key][idx], axis=1)
    return point, boot


def ha_mixed(home_means, away_means, task):
    """Equal-weight in-range home advantage with home cells from one outcome and away cells from another.
    ha_mixed(m, m, task) equals analyze.home_advantage(m, task)."""
    spec = config.TASKS[task]
    diffs = []
    for size, level in sorted(spec["range_b"]):
        hk = (spec["home"], size, level)
        for gen in spec["generators"]:
            ak = (gen, size, level)
            if gen != spec["home"] and hk in home_means and ak in away_means:
                diffs.append(home_means[hk] - away_means[ak])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.stack(diffs), axis=0) if diffs else None


def _pct(x, q):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(np.nanpercentile(x, q))


def treatments(sub, task, reps, rng, margin, r_values=()):
    """Home advantage and DiD under (a), (b) and (c), the truncation gap, and the r sensitivity.

    Returns (ha_rows, did_rows) for one task and prompt version.
    """
    models = sorted(sub["model"].unique())
    roles = {m: config.MODELS.get(m, {}).get("role", "?") for m in models}
    values = ["lo", "hi", "completed", "trunc", "unknown"] + (["d4k"] if "d4k" in sub and sub["d4k"].notna().all() else [])
    mats = joint_matrices(sub, models, values)
    p, b = joint_bootstrap(mats, reps, rng)
    ha = {
        "a": (ha_mixed(p["lo"], p["lo"], task), ha_mixed(b["lo"], b["lo"], task)),
        "b_low": (ha_mixed(p["lo"], p["hi"], task), ha_mixed(b["lo"], b["hi"], task)),
        "b_high": (ha_mixed(p["hi"], p["lo"], task), ha_mixed(b["hi"], b["lo"], task)),
        "c": (ha_mixed(p["completed"], p["completed"], task), ha_mixed(b["completed"], b["completed"], task)),
        "trunc_gap": (ha_mixed(p["trunc"], p["trunc"], task), ha_mixed(b["trunc"], b["trunc"], task)),
        "unknown_gap": (ha_mixed(p["unknown"], p["unknown"], task), ha_mixed(b["unknown"], b["unknown"], task)),
    }
    if "d4k" in p:
        ha["d"] = (ha_mixed(p["d4k"], p["d4k"], task), ha_mixed(b["d4k"], b["d4k"], task))
    shown = [t for t in ("a", "c", "d", "trunc_gap") if t in ha]
    if ha["a"][0] is None:
        return [], []
    ha_rows = []
    for j, m in enumerate(models):
        row = {"model": m, "role": roles[m]}
        for t in shown:
            row[t] = ha[t][0][j]
            row[f"{t}_ci_low"], row[f"{t}_ci_high"] = _pct(ha[t][1][:, j], 2.5), _pct(ha[t][1][:, j], 97.5)
        row["b_low"], row["b_high"] = ha["b_low"][0][j], ha["b_high"][0][j]
        row["b_ci_low"], row["b_ci_high"] = _pct(ha["b_low"][1][:, j], 2.5), _pct(ha["b_high"][1][:, j], 97.5)
        ha_rows.append(row)
    did_rows = []
    for e in [j for j, m in enumerate(models) if roles[m] == "exposed"]:
        for o, m in enumerate(models):
            if o == e:
                continue
            row = {"exposed": models[e], "versus": m, "versus_role": roles[m]}
            for t in shown:
                dp, db = ha[t][0][e] - ha[t][0][o], ha[t][1][:, e] - ha[t][1][:, o]
                c95 = np.array([_pct(db, 2.5), _pct(db, 97.5)])
                c90 = np.array([_pct(db, 5), _pct(db, 95)])
                row[t], row[f"{t}_ci_low"], row[f"{t}_ci_high"] = dp, c95[0], c95[1]
                row[f"{t}_verdict"] = analyze.verdict(dp, c95, c90, margin)
            lo_p = ha["b_low"][0][e] - ha["b_high"][0][o]
            hi_p = ha["b_high"][0][e] - ha["b_low"][0][o]
            lo_b = ha["b_low"][1][:, e] - ha["b_high"][1][:, o]
            hi_b = ha["b_high"][1][:, e] - ha["b_low"][1][:, o]
            row.update({"b_low": lo_p, "b_high": hi_p, "b_ci_low": _pct(lo_b, 2.5), "b_ci_high": _pct(hi_b, 97.5)})
            row["b_sign_identified"] = bool(lo_p > 0 or hi_p < 0)
            row["b_ci_excludes_zero"] = bool(row["b_ci_low"] > 0 or row["b_ci_high"] < 0)
            row["flips_a_to_b"] = row["a_verdict"] in ("positive", "negative") and not row["b_ci_excludes_zero"]
            # DiD(r) = DiD(a) + r * slope, exactly (unknown answers counted right with probability r everywhere)
            slope = ha["unknown_gap"][0][e] - ha["unknown_gap"][0][o]
            slope_b = ha["unknown_gap"][1][:, e] - ha["unknown_gap"][1][:, o]
            row["r_slope"] = slope
            row["r_star"] = -row["a"] / slope if abs(slope) > 1e-9 else float("nan")  # no truncation gap: no r*
            row["r_star_in_0_1"] = bool(0 <= row["r_star"] <= 1)
            # smallest common rate (grid of 0.01) at which a significant (a) DiD's 95% interval reaches 0
            a_b = ha["a"][1][:, e] - ha["a"][1][:, o]
            row["r_significance_lost"] = float("nan")
            if row["a_verdict"] in ("positive", "negative"):
                for r in np.linspace(0, 1, 101):
                    lo, hi = _pct(a_b + r * slope_b, 2.5), _pct(a_b + r * slope_b, 97.5)
                    if lo <= 0 <= hi:
                        row["r_significance_lost"] = round(float(r), 2)
                        break
            for name, r in r_values:
                if name == "4k" and "d" not in ha:  # the measured -4k rate belongs to the models in that run only
                    continue
                d_b = (ha["a"][1][:, e] - ha["a"][1][:, o]) + r * slope_b
                row[f"did_r_{name}"] = row["a"] + r * slope
                row[f"did_r_{name}_ci_low"], row[f"did_r_{name}_ci_high"] = _pct(d_b, 2.5), _pct(d_b, 97.5)
            did_rows.append(row)
    return ha_rows, did_rows


# ---------------------------------------------------------------- item properties


def logit(X, y, iters=50, ridge=1e-6):
    """Logistic regression by Newton steps: (coefficients, standard errors)."""
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ beta))
        w = p * (1 - p)
        h = X.T @ (X * w[:, None]) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(h, X.T @ (y - p) - ridge * beta)
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    p = 1 / (1 + np.exp(-X @ beta))
    h = X.T @ (X * (p * (1 - p))[:, None]) + ridge * np.eye(X.shape[1])
    return beta, np.sqrt(np.diag(np.linalg.inv(h)))


def property_tables(d):
    """Truncation by item property per model and prompt, and logistic home coefficients with and without them."""
    tabs = [rates(d, ["model", "task", "prompt_version", "home_away", "size"]).assign(property="size")]
    cd = d[(d.task == "countdown") & d.n_derivations.notna()] if "n_derivations" in d else d.iloc[:0]
    if len(cd):
        cd = cd.assign(target_bin=pd.qcut(cd.target, 3, labels=["low", "mid", "high"]).astype(str),
                       derivations_bin=pd.cut(cd.n_derivations, [-1, 2, 8, 32, 10 ** 9],
                                              labels=["1-2", "3-8", "9-32", "33+"]).astype(str),
                       distinct_bin=pd.cut(cd.n_distinct, [-1, 2, 8, 32, 10 ** 9],
                                           labels=["1-2", "3-8", "9-32", "33+"]).astype(str))
        for col in ("target_bin", "derivations_bin", "distinct_bin"):
            tabs.append(rates(cd, ["model", "task", "prompt_version", "home_away", col])
                        .rename(columns={col: "bin"}).assign(property=col))
    fu = d[(d.task == "futoshiki") & d.n_solutions.notna()] if "n_solutions" in d else d.iloc[:0]
    if len(fu):
        fu = fu.assign(solutions_bin=np.where(fu.n_solutions > 1, "2+", "1"))
        tabs.append(rates(fu, ["model", "task", "prompt_version", "home_away", "solutions_bin"])
                    .rename(columns={"solutions_bin": "bin"}).assign(property="n_solutions"))
    table = pd.concat(tabs, ignore_index=True)
    if len(cd):
        it = cd.drop_duplicates("item_id")
        summary = it.groupby(["generator", "size"]).agg(
            items=("item_id", "size"), target_mean=("target", "mean"), target_median=("target", "median"),
            derivations_median=("n_derivations", "median"), derivations_mean=("n_derivations", "mean"),
            derivations_le_2=("n_derivations", lambda x: float((x <= 2).mean())),
            distinct_median=("n_distinct", "median"), distinct_mean=("n_distinct", "mean"),
            distinct_le_2=("n_distinct", lambda x: float((x <= 2).mean())),
            spearman_derivations_distinct=("n_derivations",
                                           lambda x: float(x.rank().corr(it.loc[x.index, "n_distinct"].rank())))
        ).reset_index()
        table = pd.concat([table, summary.assign(property="items_by_generator")], ignore_index=True)

    fits = []
    if len(cd):
        for (model, pv), g in cd.groupby(["model", "prompt_version"]):
            y = g.trunc.to_numpy()
            if y.sum() < 10:
                continue
            home = (g.home_away == "home").to_numpy(float)
            base = np.column_stack([np.ones(len(g)), home])
            common = [base, (g["size"] == 4).to_numpy(float), np.log(g.target.to_numpy(float))]
            adj = np.column_stack(common + [np.log1p(g.n_derivations.to_numpy(float))])
            adj_d = np.column_stack(common + [np.log1p(g.n_distinct.to_numpy(float))])
            for name, X in (("home only", base), ("home + numbers, log target, log derivations", adj),
                            ("home + numbers, log target, log distinct solutions", adj_d)):
                beta, se = logit(X, y)
                row = {"model": model, "prompt_version": pv, "model_terms": name, "n": len(g), "events": int(y.sum()),
                       "home_log_odds": beta[1], "home_se": se[1],
                       "separation": bool(se.max() > 10)}  # a term with no events on one side: estimate unusable
                if X.shape[1] > 2:
                    row.update({"size4": beta[2], "size4_se": se[2], "log_target": beta[3], "log_target_se": se[3],
                                "log_solutions_term": beta[4], "log_solutions_term_se": se[4],
                                "events_per_parameter": round(y.sum() / X.shape[1], 1)})
                fits.append(row)
    return table, pd.DataFrame(fits)


# ---------------------------------------------------------------- what the larger budget made of truncated answers


def load_texts(responses_dir, model):
    out = {}
    for f in sorted(Path(responses_dir, model).glob("*.jsonl")):
        if f.name == "run_log.jsonl":
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[(r["item_id"], r["prompt_version"], r["sample"])] = r["text"]
    return out


def budget_followup(pilot, diag, responses_dir=None):
    """For answers the pilot truncated: the -4k run's outcome on the same item, prompt and sample.

    continuation = the -4k text starts with the pilot text (same seeded sampling), so it is what that very
    answer became with 4x the budget; otherwise the -4k answer is a fresh sample on the same item.
    """
    keys = ["model", "item_id", "prompt_version", "sample"]
    p = pilot[pilot.model.isin(diag.model.unique())]
    m = p.merge(diag[keys + ["trunc", "correct"]], on=keys, suffixes=("", "_4k"))
    m = m[m.trunc == 1].copy()
    m["kind"] = "all"
    if responses_dir is not None:
        cont = []
        for model, g in m.groupby("model"):
            t1, t4 = load_texts(responses_dir, model), load_texts(responses_dir, model + SUFFIX_4K)
            for r in g.itertuples():
                k = (r.item_id, r.prompt_version, r.sample)
                cont.append((r.Index, k in t1 and k in t4 and t4[k].startswith(t1[k])))
        flag = pd.Series(dict(cont))
        m = pd.concat([m, m.assign(kind=np.where(flag.reindex(m.index), "continuation", "fresh sample"))])
    g = m.groupby(["model", "prompt_version", "home_away", "region", "kind"])
    out = g.agg(truncated_1k=("trunc", "size"), correct_4k=("correct_4k", "sum"), truncated_4k=("trunc_4k", "sum"))
    out = out.reset_index()
    out["solved_rate_4k"] = out.correct_4k / out.truncated_1k
    ci = [wilson(r.correct_4k, r.truncated_1k) for r in out.itertuples()]
    out["ci_low"], out["ci_high"] = [c[0] for c in ci], [c[1] for c in ci]
    return out


def impute_from_4k(pilot, diag):
    """Treatment (d): column d4k = the pilot outcome, with each unknown (truncated, not correct) answer replaced by
    the -4k outcome on the same item, prompt and sample. Only for models in the -4k run (others: no d4k)."""
    keys = ["model", "item_id", "prompt_version", "sample"]
    m = pilot.merge(diag[keys + ["correct"]].rename(columns={"correct": "correct_4k"}), on=keys, how="left")
    m["d4k"] = np.where(m["unknown"] == 1, m["correct_4k"], m["lo"])
    m.loc[m["correct_4k"].isna(), "d4k"] = np.nan
    return m.drop(columns="correct_4k")


# ---------------------------------------------------------------- driver


def run(d, out_dir, reps, seed, margin, r_values=()):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rates(d, ["model", "role", "task", "prompt_version", "region", "home_away"]).to_csv(out / "rates_by_side.csv",
                                                                                       index=False)
    rates(d, ["model", "role", "task", "prompt_version", "home_away", "size", "level"]).to_csv(
        out / "rates_by_cell.csv", index=False)
    ha_all, did_all = [], []
    for i, ((task, pv), sub) in enumerate(sorted(d[d.region == "in_range"].groupby(["task", "prompt_version"]))):
        rng = np.random.default_rng([seed, i])
        ha_rows, did_rows = treatments(sub, task, reps, rng, margin, r_values)
        ha_all += [{"task": task, "prompt_version": pv, **r} for r in ha_rows]
        did_all += [{"task": task, "prompt_version": pv, **r} for r in did_rows]
    pd.DataFrame(ha_all).to_csv(out / "home_advantage_treatments.csv", index=False)
    pd.DataFrame(did_all).to_csv(out / "did_treatments.csv", index=False)
    table, fits = property_tables(d)
    table.to_csv(out / "rates_by_property.csv", index=False)
    fits.to_csv(out / "logit_home.csv", index=False)
    return pd.DataFrame(ha_all), pd.DataFrame(did_all)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", default=config.RESULTS_DIR / "scores_pilot.csv")
    ap.add_argument("--diag", default=config.RESULTS_DIR / "diag_4k" / "scores.csv")
    ap.add_argument("--responses-dir", default=config.RESPONSES_DIR, help="read only, for the continuation check")
    ap.add_argument("--items-dir", default=config.ITEMS_DIR)
    ap.add_argument("--out-dir", default=config.RESULTS_DIR / "truncation")
    ap.add_argument("--reps", type=int, default=config.BOOTSTRAP_REPS)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out_dir)
    raw = {name: pd.read_csv(path) for name, path in (("pilot", args.pilot), ("diag_4k", args.diag)) if Path(path).exists()}
    props = item_properties(pd.concat(raw.values()).item_file, args.items_dir)
    data = {name: prepare(df, props) for name, df in raw.items()}
    follow = None
    if "pilot" in data and "diag_4k" in data:
        follow = budget_followup(data["pilot"], data["diag_4k"], args.responses_dir)
        out.mkdir(parents=True, exist_ok=True)
        follow.to_csv(out / "budget_followup.csv", index=False)
    r_values = [("0.1", 0.1), ("0.25", 0.25), ("0.5", 0.5)]
    r_pilot = list(r_values)
    if follow is not None:
        # the -4k solved rate of pilot-truncated answers (all three models and both sides pooled, in range)
        f = follow[(follow.kind == "all") & (follow.region == "in_range")]
        r_pilot.insert(0, ("4k", float(f.correct_4k.sum() / max(f.truncated_1k.sum(), 1))))
        data["pilot"] = impute_from_4k(data["pilot"], data["diag_4k"])
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    for name, d in data.items():
        ha, did = run(d, out / name, args.reps, args.seed, config.EQUIVALENCE_MARGIN,
                      r_pilot if name == "pilot" else r_values)
        folders = sorted(raw[name].model.unique())  # the response folders of this run (-4k names kept)
        loop_counts(args.responses_dir, folders).to_csv(out / name / "loops.csv", index=False)
        print(f"== {name}")
        print(did.round(3).to_string(index=False))
    if follow is not None:
        print(follow.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
