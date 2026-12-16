"""Independent checks of strict pilot statistics. No response access or scoring."""
import argparse
import hashlib
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

import config


def _panel(df, task, version):
    d = df[(df.task == task) & (df.prompt_version == version)]
    spec = config.TASKS[task]
    keys = ["generator", "size", "level"]
    if d.empty or d.duplicated(["model", "item_id", "sample"]).any():
        raise ValueError("empty panel or duplicate samples")
    if not d.correct.isin([0, 1]).all() or d.wrapper_version.nunique() != 1:
        raise ValueError("need binary scores and a common wrapper")
    if d.groupby("model").role.nunique().ne(1).any():
        raise ValueError("inconsistent role")
    if d.drop_duplicates(keys + ["item_id"]).item_id.duplicated().any():
        raise ValueError("item belongs to multiple cells")
    y = d.groupby(keys + ["item_id", "model"]).correct.mean().unstack()
    cells = list(itertools.product(spec["generators"], spec["sizes"], spec["levels"]))
    if set(y.index.droplevel("item_id")) != set(cells) or y.isna().any().any():
        raise ValueError("incomplete grid or unmatched model items")
    return y, d.groupby("model").role.first()


def _statistics(df, task, version, reps, seed):
    """Each row is a cell contrast. Column zero holds the original estimate."""
    y, roles = _panel(df, task, version)
    spec = config.TASKS[task]
    rng = np.random.default_rng(seed)
    cells = {}
    for key, block in y.groupby(level=[0, 1, 2], sort=True):
        x = block.to_numpy()
        draws = np.empty((reps + 1, len(roles)))
        draws[0] = x.mean(axis=0)
        for start in range(1, reps + 1, 512):
            chunk = draws[start:start + 512]
            indices = rng.choice(len(x), (len(chunk), len(x)))
            chunk[:] = x[indices].mean(axis=1)
        cells[key] = draws

    groups = {"G1": [], "G2": [], "G4": [], "away_B": []}
    for (generator, size, level), draws in cells.items():
        inside = (size, level) in spec["range_b"]
        if generator == spec["home"]:
            groups["G1" if inside else "G2"].append(draws)
        else:
            groups["G4"].append(draws)
            if inside:
                groups["away_B"].append(draws)
    groups["gold"] = groups["G2"] + groups["G4"]
    estimates = {name: np.mean(values, axis=0) for name, values in groups.items()}
    estimates["ha"] = estimates["G1"] - estimates.pop("away_B")
    result = {(name, m, ""): values[:, j] for name, values in estimates.items()
              for j, m in enumerate(y.columns)}
    for m in roles[roles == "exposed"].index:
        for other in y.columns.drop(m):
            result["did", m, other] = result["ha", m, ""] - result["ha", other, ""]
    return result, y


def _points(df, task, version, name):
    stats, _ = _statistics(df, task, version, 0, 0)
    return {(m if not o else (m, o)): float(x[0])
            for (q, m, o), x in stats.items() if q == name}


def home_advantage(df, task, version):
    return _points(df, task, version, "ha")


def did(df, task, version):
    return _points(df, task, version, "did")


def bootstrap_paired(df, reps=2000, seed=0):
    """Return paired replicate arrays keyed by task, prompt, quantity and models."""
    return {(t, v, *key): x[1:] for (t, v), part in df.groupby(["task", "prompt_version"])
            for key, x in _statistics(part, t, v, reps, seed)[0].items()}


def flags(lo, hi, left, right):
    return (lo > 1e-12) | (hi < -1e-12), (left >= -.03 - 1e-12) & (right <= .03 + 1e-12)


def zero_upper(n):
    return -np.expm1(np.log(.05) / n)


def floor_simulation(trials=1000, reps=2000, seed=42):
    """Independent Bernoulli models, 4 home and 4 away cells, 50 paired items each.

    Conditional on observed +/- discordances, draw counts by two binomials.
    This is exactly resampling the paired differences (+1, -1, 0).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for p in (0., .01, .05, .10):
        q = p * (1 - p)
        pos, neg, _ = rng.multinomial(50, [q, q, 1 - 2*q], (trials, 8)).T
        delta = np.zeros((trials, reps), dtype=np.int16)
        for j, (a, b) in enumerate(zip(pos, neg)):
            plus = rng.binomial(50, a[:, None] / 50, delta.shape)
            cond = np.divide(b, 50-a, out=np.zeros(trials), where=a < 50)
            minus = rng.binomial(50-plus, cond[:, None])
            delta += (1 if j < 4 else -1) * (plus-minus)
        intervals = np.percentile(delta / 200., [2.5, 97.5, 5, 95], axis=1)
        rows.append((p, *(float(x.mean()) for x in flags(*intervals))))
    return rows


def pilot(path):
    data = pd.read_csv(path)
    selected = data.item_file.str.endswith("_eval_pilot.jsonl", na=False)
    if selected.any():
        data = data[selected]
    return data[~data.model.str.endswith("-4k") & (data.model != "r1-distill-qwen-7b")]

def _reference(analysis, part, task, reps, seed):
    raw = analysis.analyze_subset(analysis.item_level(part), task, reps,
                                  np.random.default_rng(seed), .03)
    ref = {}
    for r in raw["sets"] + raw["ha"]:
        key = r.get("set", "ha"), r["model"], ""
        ref[key] = (r.get("acc", r.get("home_advantage")), r["ci_low"], r["ci_high"])
    for r in raw["did"]:
        ref["did", r["exposed"], r["versus"]] = tuple(
            r[k] for k in ("did", "ci95_low", "ci95_high", "ci90_low", "ci90_high"))
    return ref


def compare(df, analysis, reps=2000, seed=0):
    rows = []
    for (task, version), part in df.groupby(["task", "prompt_version"]):
        stats, y = _statistics(part, task, version, reps, seed)
        ref = _reference(analysis, part, task, reps, seed)
        if stats.keys() != ref.keys():
            raise ValueError(f"quantity mismatch: {stats.keys() ^ ref.keys()}")

        def add(name, model, other, ours, theirs=None):
            diff = None if theirs is None else abs(float(ours) - float(theirs))
            # Common random numbers cancel Monte Carlo error for identical statistics.
            label = "convention" if diff is None else ("exact" if diff <= 1e-9 else "discrepancy")
            rows.append((name, task, version, model, other, float(ours), theirs, diff, label))

        for key, series in stats.items():
            name, model, other = key
            bounds = np.percentile(series[1:], [2.5, 97.5, 5, 95])
            values = (series[0], *bounds)
            suffix = ("", "_lo95", "_hi95", "_lo90", "_hi90")
            for ending, a, b in zip(suffix, values, ref[key]):
                add(name + ending, model, other, a, b)
            if name == "did":
                lo, hi, left, right = np.round(ref[key][1:], 9)
                # Derive both flags separately from the reference endpoints.
                derived = [lo > 0 or hi < 0, left >= -.03 and right <= .03]
                for flag, a, b in zip(("excludes_zero95", "inside_margin90"), flags(*bounds), derived):
                    add(flag, model, other, int(a), int(b))
        for cell, group in y.groupby(level=[0, 1, 2]):
            for model in group.columns[group.sum() == 0]:
                add("zero_upper95_" + "_".join(map(str, cell)), model, "", zero_upper(len(group)))
    return pd.DataFrame(rows, columns="quantity task prompt_version model versus ours analyze_py abs_diff class".split())


def power_check(power, trials=20000):
    """Simulate an ICC mixture via shared vs independent trials per item."""
    rng = np.random.default_rng(224)
    exposed = ((.15, .28), (.06, .17))
    other = ((.09, .12), (.08, .11))
    for rho in (0., .3, 1.):
        total = np.zeros(trials)
        for rates, k, sign in ((exposed, 4, 1), (other, 2, -1)):
            for side, probs in zip((1, -1), rates):
                for p in probs:
                    shared = rng.binomial(50, rho, trials)
                    successes = k*rng.binomial(shared, p) + rng.binomial(k*(50-shared), p)
                    total += sign * side * successes / (100*k)
        yield rho, power.se_did(exposed, other, 50, 4, rho, 2), total.std(ddof=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--reference", type=Path, default=Path(__file__).with_name("analyze.py"))
    parser.add_argument("--power", type=Path)
    args = parser.parse_args()
    import importlib.util

    def load(path):
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    df = pilot(args.scores)
    analysis = load(args.reference)
    results = compare(df, analysis, args.reps, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out / "statcheck_compare.csv", index=False)
    lines = [
        "# Strict paired verification", "",
        f"Input SHA256 {hashlib.sha256(args.scores.read_bytes()).hexdigest()}",
        f"Analysis SHA256 {hashlib.sha256(args.reference.read_bytes()).hexdigest()}",
        f"Used {len(df)} rows, {args.reps} replicates, seed {args.seed}.",
        "Pilot files selected when present. Excludes R1 7B and diagnostic -4k models.",
        str(results['class'].value_counts().to_dict()),
        "Exact means within 1e-9 with common draws. Differences are discrepancies,",
        "with no independent Monte Carlo allowance. Convention denotes extra zero-cell",
        "one-sided bounds (independent items, any success per item), absent from analyze.py.",
        "Both flags derive from endpoints, independently of verdict label precedence.",
        "", "## DiD estimates and intervals", "",
        "~~~", results[results.quantity.str.startswith('did')].to_string(index=False), "~~~",
        "", "## Null simulation", "",
        f"{args.trials} trials, seed 42, 2000 paired resamples, four cells per side,",
        "50 independent paired items each, independent models with identical rates.",
        f"Maximum Monte Carlo SE of rates {0.5/np.sqrt(args.trials):.4f}.",
        "True equivalence holds here. Containment is not a false equivalence rate.", "",
        "| accuracy | excludes zero (95%) | inside ±3 points (90%) |",
        "|---|---|---|",
    ]
    for p, a, b in floor_simulation(args.trials):
        lines.append(f"| {p:.1%} | {a:.2%} | {b:.2%} |")
    if args.power:
        lines.extend(["", "## Power SE check", "",
                      f"Power SHA256 {hashlib.sha256(args.power.read_bytes()).hexdigest()}",
                      "20,000 independent trials per ICC, seed 224, 50 items, 4 vs 2 samples.",
                      "Approximate relative Monte Carlo SE 0.5%.", ""])
        for rho, analytic, empirical in power_check(load(args.power)):
            lines.append(f"- ICC {rho} gives analytic {analytic:.6f}, simulated {empirical:.6f}.")
    lines.extend(["", "## Limits", "",
                  "Analysis code was seen during IRT-0. The estimator was rederived from the",
                  "definitions before reopening it, so this was not a blinded replication.",
                  "Shared task config and matched random streams. No raw answer, parser,",
                  "ranking, lenient, selection, difficulty or dependence validation.",
                  "The power check assumes zero covariance across models. Negative pairing",
                  "covariance could make that formula optimistic."])
    (args.out / "statcheck_report.md").write_text("\n".join(lines)+"\n", encoding="utf8")
    if (results["class"] == "discrepancy").any():
        raise SystemExit("discrepancies found")


if __name__ == "__main__":
    main()

