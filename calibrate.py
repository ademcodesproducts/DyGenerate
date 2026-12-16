"""Pilot calibration and deterministic recovery studies. No inference or scoring."""
import argparse
import json
import math
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from irt import build_response_matrix, fit_lltm, fit_rasch, item_features


def correlation(x, y):
    if min(np.std(x), np.std(y)) < 1e-10:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def coverage_range(n):
    mass = [math.comb(n, i)*.95**i*.05**(n-i) for i in range(n+1)]
    return np.searchsorted(np.cumsum(mass), [.025, .975]).tolist()


def simulate(seed, tau, offset):
    rng = np.random.default_rng(seed)
    theta = np.linspace(-2, 2, 12)
    g = np.repeat([-1., 1.], 600)
    size = np.tile(np.repeat([-1., 0., 1.], 200), 2) * np.sqrt(1.5)
    x = np.column_stack([np.ones(len(g)), g, size, g*size])
    truth = np.array([offset, .6, .64, .48])
    systematic = x@truth  # Var = .36 + .4096 + .2304
    b = systematic + rng.normal(0, tau, len(g))
    y = rng.binomial(1, 1/(1 + np.exp(b - theta[:, None])))
    weights = np.ones_like(y)
    free = fit_rasch(y, weights)
    fit = fit_lltm(y, weights, x)
    # Unseen item draws on the same generator grid. No fit responses reused.
    valid_size = rng.choice(np.unique(size), len(g))
    valid = np.column_stack([np.ones(len(g)), g, valid_size, g*valid_size])
    target = valid@truth
    held_b = target + rng.normal(0, tau, len(g))
    pred = valid@fit["eta"]
    row = dict(seed=seed, tau=tau, offset=offset, oracle=1/math.sqrt(1+tau*tau),
               systematic=correlation(pred, target), total=correlation(pred, held_b),
               free=correlation(free["b_free"], b), variance=fit["resid_var"],
               converged=fit["converged"], rasch_converged=free["converged"],
               extreme_models=int(sum(fit["extreme_models"])),
               extreme_items=int(sum(fit["extreme_items"])))
    for j, (error, se) in enumerate(zip(fit["eta"]-truth, fit["eta_se"])):
        row[f"error{j}"] = error
        row[f"se{j}"] = se
    return row


def study(out, n=20):
    data, summary = [], []
    low, high = coverage_range(n)
    for design, (tau, offset) in enumerate([(0, 0), (1, 0), (1, 6)]):
        runs = pd.DataFrame([simulate(31000 + 100*design + i, tau, offset) for i in range(n)])
        data.append(runs)
        for j, term in enumerate(("intercept", "generator", "size", "interaction")):
            errors = runs[f"error{j}"]
            count = int((abs(errors) <= 1.96*runs[f"se{j}"]).sum())
            summary.append(dict(tau=tau, offset=offset, term=term, covered=count, seeds=n,
                                outside=not low <= count <= high, bias=errors.mean(),
                                rmse=np.sqrt((errors**2).mean())))
    frame = pd.concat(data, ignore_index=True)
    frame.to_csv(out/"simulation.csv", index=False)
    coverage = pd.DataFrame(summary)
    coverage.to_csv(out/"coverage.csv", index=False)
    table = frame.groupby(["tau", "offset"]).agg(
        {"systematic":"median", "total":"median", "oracle":"first", "free":"median",
         "variance":"median", "converged":"sum", "rasch_converged":"sum",
         "extreme_items":"sum", "extreme_models":"sum"})
    passed = table.loc[(0, 0), "systematic"] >= .95
    text = [
        "# Simulation recovery", "",
        f"Reference median systematic r ≥ .95 met = {bool(passed)}.",
        f"{n} seeds per design. Medians except summed convergence and extreme counts.",
        "Free recovery uses fitting items. Both prediction metrics use fresh items.",
        "The oracle applies to total difficulty only.", "", "~~~", table.to_string(), "~~~",
        f"Exact central 95% range at nominal .95 is {low} to {high} of {n}.",
        f"Nominal Monte Carlo SE {math.sqrt(.95*.05/n):.3f}. Intervals use local curvature.",
        "Outside indicates marginal coverage outside that range. Sparse fits can be",
        "prior-sensitive. Treat flagged interval estimates as uncalibrated.",
        "~~~", coverage.to_string(index=False), "~~~"]
    (out/"simulation_report.md").write_text("\n".join(text)+"\n", encoding="utf8")

def _design(features):
    """Standardize varying columns only, with intercept retained."""
    x = features.to_numpy(float)
    return np.column_stack([np.ones(len(x)), (x[:, 1:] - x[:, 1:].mean(0))/x[:, 1:].std(0)])


def pilot_fit(data, items, task, version, out, seed=42):
    out.mkdir(parents=True, exist_ok=True)
    y, w, meta = build_response_matrix(data, task, version)
    raw = pd.DataFrame([item_features(items[i]) for i in meta.index], index=meta.index)
    x = _design(raw)
    free = fit_rasch(y, w)
    fit = fit_lltm(y, w, x)
    pred, b = fit["b_pred"], free["b_free"]
    informative = ~free["extreme_items"]
    roles = data.groupby("model").role.first()
    meta.assign(b_free=b, b_free_se=free["b_free_se"], b_pred=pred,
                b_pred_se=fit["b_pred_se"], resid=b-pred, n_models=(w > 0).sum(axis=0),
                informative=informative).to_csv(out/"item_difficulty.csv")
    pd.DataFrame(dict(model=y.index, task=task, theta=fit["theta"], theta_se=fit["theta_se"],
                      n_items=(w > 0).sum(axis=1).values, role=roles.loc[y.index].values,
                      extreme=fit["extreme_models"], theta_free=free["theta"],
                      theta_free_se=free["theta_se"])).to_csv(out/"model_ability.csv", index=False)

    # New generators have no fitted intercept or slope. Only shared terms transfer.
    shared = ["intercept", "size"] + (["level"] if task == "futoshiki" else [])
    transfer = {}
    for name in sorted(meta.generator.unique()):
        test = (meta.generator == name).to_numpy()
        z = raw[shared].to_numpy(float, copy=True)
        scale = z[~test, 1:].std(0)
        z[:, 1:] = (z[:, 1:] - z[~test, 1:].mean(0))/scale
        held = fit_lltm(y.values[:, ~test], w.values[:, ~test], z[~test])
        inferred = z[test]@held["eta"]
        transfer[name] = dict(r=correlation(inferred, b[test]),
                              mean_error=float(np.mean(inferred-b[test])),
                              converged=held["converged"])
    halves = np.array_split(np.random.default_rng(seed).permutation(len(y)), 2)
    split = None
    if len(halves[1]) and all((w.values[h].sum(0) > 0).all() for h in halves):
        split = correlation(*(fit_rasch(y.values[h], w.values[h])["b_free"] for h in halves))
    r = correlation(pred, b)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                         capture_output=True, text=True)
    verdict = "underpowered" if len(y) < 8 else "pilot only"
    if r is None or r < .70:
        verdict += " — fall back to a pre-calibrated bank if reliable anchors exist"
    else:
        verdict += " — threshold reached in sample only"
    summary = dict(task=task, prompt_version=version, method="penalized marginal LLTM and free Rasch",
                   git_commit=git.stdout.strip() or None, seed=seed, n_models=len(y), n_items=len(b),
                   informative=int(informative.sum()), converged=fit["converged"] and free["converged"],
                   residual_variance=float(fit["resid_var"]), predicted_vs_free=r,
                   informative_r=correlation(pred[informative], b[informative]) if informative.any() else None,
                   leave_one_generator_out=transfer, split_half=split, gate_b=verdict,
                   coefficients=dict(zip(raw.columns, fit["eta"].tolist())),
                   coefficient_se=dict(zip(raw.columns, fit["eta_se"].tolist())))
    (out/"fit_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf8")
    lines = [
        f"# {task} / {version} pilot", "", f"Gate B is {verdict}. No final pass is possible.",
        f"{len(y)} provisional comparators, {len(b)} items, {informative.sum()} mixed outcomes.",
        f"Converged = {summary['converged']}. Predicted versus free r = {r}.",
        f"Respondent split-half r = {split}. Shared-feature transfer by held generator", ""]
    for name, values in transfer.items():
        lines.append(f"- {name} r = {values['r']}, mean error = {values['mean_error']:.3f} logits")
    lines.extend(["", "This reuses the same pilot items. No clean training certification or",
                  "independent calibration pool. Extreme estimates depend on the penalty.",
                  "The transfer diagnostic compares against joint free estimates.",
                  "Curvature errors exclude item residuals and model-family uncertainty."])
    (out/"calibration_report.md").write_text("\n".join(lines)+"\n", encoding="utf8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--items", type=Path, default=Path(__file__).with_name("items"))
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    if not (args.simulate or args.scores):
        parser.error("specify --scores or --simulate")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.simulate:
        study(args.out)
    if args.scores:
        data = pd.read_csv(args.scores)
        panel = {"qwen2.5-7b", "qwen2.5-7b-instruct", "qwen2.5-3b", "qwen2.5-3b-instruct"}
        data = data[data.item_file.str.endswith("_eval_pilot.jsonl") & data.model.isin(panel)]
        if data.empty:
            parser.error("no eligible pilot scores")
        items = {}
        for file in sorted(args.items.glob("*_eval_pilot.jsonl")):
            for line in file.read_text(encoding="utf8").splitlines():
                item = json.loads(line)
                if item["id"] in items:
                    raise ValueError("duplicate item in pilot files")
                items[item["id"]] = item
        for task, version in sorted(set(zip(data.task, data.prompt_version))):
            result = pilot_fit(data, items, task, version, args.out/task/version)
            print(task, version, result["converged"], result["informative"], result["predicted_vs_free"])


if __name__ == "__main__":
    main()
