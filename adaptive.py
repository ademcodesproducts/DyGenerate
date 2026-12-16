"""EXP4-0. Fixed-budget replay of stored answers and a planted-effect experiment."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import irt

BUDGETS = (5, 10, 20, 50, 100)
METHODS = ("range", "full", "bank", "adaptive", "screen")
SEED = 29804


def prob(x):
    return 1 / (1 + np.exp(-np.clip(x, -35, 35)))


def ability(y, b, keep=True):
    """Rasch MAP with unit normal prior. Bracket Newton to handle response extremes."""
    theta = np.zeros(len(y))
    lo, hi = theta - 10, theta + 10
    for _ in range(14):
        p = prob(theta[:, None] - b)
        score = ((y - p) * keep).sum(1) - theta
        if abs(score).max() < 1e-8:
            break
        lo = np.where(score > 0, theta, lo)
        hi = np.where(score < 0, theta, hi)
        step = theta + score / (1 + (p * (1 - p) * keep).sum(1))
        theta = np.where((step >= lo) & (step <= hi), step, (lo + hi) / 2)
    return theta


def choose(y, b, region, priority, method, k):
    """Indices only. Adaptive selection reads responses after choosing each item."""
    if len(b) < k or y.shape != priority.shape or y.shape[1] != len(b):
        raise ValueError("incompatible bank or budget")
    if method == "range":
        if (region == 0).sum() < k:
            raise ValueError("too few home in-range items")
        return np.argsort(priority + 2 * (region != 0))[:, :k]
    if method == "full":
        return np.argsort(priority)[:, :k]
    if method == "bank":
        return np.argsort(abs(b) + priority * 1e-10)[:, :k]
    if method != "adaptive":
        raise ValueError(method)
    rows = np.arange(len(y))
    order = np.empty((len(y), k), int)
    used = np.zeros_like(y, bool)
    theta = np.zeros(len(y))
    regions = np.unique(region)
    for t in range(k):
        # One forced pass per two cycles. The second cycle is unconstrained.
        turn = t % (2 * len(regions))
        cost = abs(theta[:, None] - b) + priority * 1e-10
        cost[used] = np.inf
        if turn < len(regions):
            mask = region != regions[turn]
            restrict = (~used[:, ~mask]).any(axis=1)
            cost[restrict[:, None] & mask] = np.inf
        j = cost.argmin(1)
        order[:, t] = j
        used[rows, j] = True
        past = order[:, : t + 1]
        theta = ability(y[rows[:, None], past], b[past])
    return order


def residuals(y, b, r, groups):
    out = []
    for g in groups:
        inside = r == g
        theta = ability(y, b, ~inside)
        p = prob(theta[:, None] - b)
        z = ((y - p) * inside).sum(1) / np.sqrt(
            np.maximum(1e-12, (p * (1 - p) * inside).sum(1))
        )
        out.append(np.where(inside.any(1) & (~inside).any(1), z, -np.inf))
    return np.column_stack(out)


def cutoffs(b, region, rng, n=512):
    """Parametric maximum-residual null, including response-dependent selection."""
    y = rng.random((n, len(b))) < prob(rng.normal(size=(n, 1)) - b)
    order = choose(y, b, region, rng.random(y.shape), "adaptive", max(BUDGETS))
    limits = {}
    for k in BUDGETS:
        idx = order[:, :k]
        z = residuals(
            np.take_along_axis(y, idx, 1), b[idx], region[idx], np.unique(region)
        )
        limits[k] = np.quantile(z.max(1), 0.95, method="higher")
    return limits


def replay(y, b, region, gold_b, priority, limits):
    if not np.isin(y, [0, 1]).all() or not np.isfinite(b).all():
        raise ValueError("invalid responses or difficulties")
    for method in METHODS[:-1]:
        order = choose(y, b, region, priority, method, max(BUDGETS))
        for k in BUDGETS:
            idx = order[:, :k]
            answers = np.take_along_axis(y, idx, 1)
            d, r = b[idx], region[idx]
            for name in [method, "screen"] if method == "adaptive" else [method]:
                keep = np.ones_like(answers, bool)
                if name == "screen":
                    groups = np.unique(region)
                    z = residuals(answers, d, r, groups)
                    for j, g in enumerate(groups):
                        keep &= ~((z[:, j, None] > limits[k]) & (r == g))
                theta = ability(answers, d, keep)
                predicted = prob(theta[:, None] - gold_b).mean(1)
                yield (
                    name,
                    k,
                    predicted,
                    answers.mean(1),
                    ~keep.all(1),
                    ((~keep) & (r == 0)).any(1),
                )


def rank_metrics(scores, gold, significant):
    i, j = np.triu_indices(len(gold), 1)
    x = np.sign(np.round(scores[i] - scores[j], 12))
    z = np.sign(np.round(gold[i] - gold[j], 12))
    den = np.sqrt(np.count_nonzero(x) * np.count_nonzero(z))
    return {
        "tau": x @ z / den if den else np.nan,
        "pairs": int(significant.sum()),
        "reversal": float((x[significant] * z[significant] < 0).mean())
        if significant.any()
        else np.nan,
        "ties": float((x == 0).mean()),
    }


def metrics(score, raw, gold, pairs, significant):
    result = rank_metrics(score, gold, significant)
    result["raw_tau"] = rank_metrics(raw, gold, significant)["tau"]
    for key, v in (("pred", score), ("raw", raw)):
        err = (v - gold)[pairs[:, 1]] - (v - gold)[pairs[:, 0]]
        result[key + "_mean"] = v.mean()
        result[key + "_change_error_pp"] = 100 * err.mean()
        result[key + "_mae_pp"] = 100 * abs(err).mean()
    return result


def design(x, fit):
    x = x.astype(float).copy()
    scale = x[fit].std(0)
    vary = scale > 1e-10
    x = (x[:, vary] - x[fit][:, vary].mean(0)) / scale[vary]
    x = np.column_stack([np.ones(len(x)), x])
    # Keep independent columns only, in prespecified order.
    cols = []
    for j in range(x.shape[1]):
        if np.linalg.matrix_rank(x[fit][:, cols + [j]]) > len(cols):
            cols.append(j)
    return x[:, cols]


def split(meta, rng):
    # Reserve all 100 G1 items for testing, even at the largest budget.
    part = np.full(len(meta), "test", dtype="U5")
    for key, indices in meta.groupby(["generator", "size", "level"]).indices.items():
        if meta.iloc[indices[0]].zone == 0:
            continue
        if len(indices) != 50:
            raise ValueError(f"incomplete cell {key}")
        ids = rng.permutation(indices)
        part[ids[:10]] = "fit"
        part[ids[10:30]] = "gold"
    return part


def real(data, task, prompt, seed, repeats):
    rng = np.random.default_rng(seed)
    y, w, meta = irt.build_response_matrix(data, task, prompt, exclude_roles=())
    y = y.loc[(w == 1).all(axis=1)]
    roles = data.groupby("model").role.first().loc[y.index]
    meta = meta.join(
        data.drop_duplicates("item_id").set_index("item_id")[["home_away", "region"]]
    )
    home = (meta.home_away == "home").to_numpy(int)
    meta["zone"] = 2 * (1 - home) + (meta.region != "in_range").astype(int)
    part = split(meta, rng)
    fit, test, gold = (part == label for label in ("fit", "test", "gold"))
    size, level = meta["size"].to_numpy(), meta.level.to_numpy()
    x = design(np.column_stack([size, level, home, home * size, home * level]), fit)
    anchors = y.index.str.startswith("qwen2.5-")
    cal = y.to_numpy()[anchors][:, fit]
    model = irt.fit_lltm(cal, np.ones_like(cal), x[fit])
    if not model["converged"]:
        raise ValueError("calibration did not converge")
    b = x @ model["eta"]
    zone = meta.zone.to_numpy()[test]
    answers = y.to_numpy()[:, test]
    truth = y.to_numpy()[:, gold]
    g = truth.mean(1)
    i, j = np.triu_indices(len(g), 1)
    boot = np.zeros((2000, len(g)))
    for ids in meta[gold].groupby(["generator", "size", "level"]).indices.values():
        boot += (
            truth[:, rng.choice(ids, (len(boot), len(ids)))].sum(2).T / truth.shape[1]
        )
    lo, hi = np.percentile(boot[:, i] - boot[:, j], [2.5, 97.5], axis=0)
    sig = (lo > 0) | (hi < 0)
    pair = np.array([[list(roles).index("parent"), list(roles).index("exposed")]])
    limits = cutoffs(b[test], zone, rng)
    trials = np.tile(answers, (repeats, 1))
    priority = np.repeat(rng.random((repeats, test.sum())), len(y), axis=0)
    for method, k, score, raw, flags, _ in replay(
        trials, b[test], zone, b[gold], priority, limits
    ):
        for rep, (v, u) in enumerate(
            zip(score.reshape(repeats, -1), raw.reshape(repeats, -1))
        ):
            yield {
                "method": method,
                "k": k,
                "repeat": rep,
                "models": len(y),
                "fit": fit.sum(),
                "test": test.sum(),
                "gold": gold.sum(),
                "flag": flags.reshape(repeats, -1)[rep].mean(),
                "gold_change_pp": 100 * (g[pair[0, 1]] - g[pair[0, 0]]),
                **metrics(v, u, g, pair, sig),
            }


def simulation(seed, n=128, boost=2.0):
    rng = np.random.default_rng(seed)
    zone = np.repeat(np.arange(4), 120)
    home = (zone < 2).astype(float)
    size = np.tile(np.repeat(np.arange(4), 60), 2)
    x = np.column_stack([np.ones(len(zone)), size, home, home * size])
    beta = np.array([-1.0, 0.7, 0.25, -0.1])
    b = x @ beta
    cal = rng.random((24, len(b))) < prob(rng.normal(size=(24, 1)) - b)
    model = irt.fit_lltm(cal, np.ones_like(cal), x)
    if not model["converged"]:
        raise ValueError("simulation calibration failed")
    pred = x @ model["eta"]
    theta = rng.normal(size=(n, 1))
    base = prob(theta - b)
    after = prob(theta - b + boost * (zone == 0))
    y = rng.random((2 * n, len(b))) < np.vstack([base, after])
    gold = base[:, zone != 0].mean(1)
    limits = cutoffs(pred, zone, rng)
    priority = np.tile(rng.random((n, len(b))), (2, 1))
    pair = np.column_stack([np.arange(n), np.arange(n) + n])
    sig = np.ones(n * (n - 1) // 2, bool)
    for method, k, v, u, f, h in replay(
        y, pred, zone, pred[zone != 0], priority, limits
    ):
        row = metrics(v, u, np.tile(gold, 2), pair, np.zeros(n * (2 * n - 1), bool))
        row.update(rank_metrics(v[n:], gold, sig))
        row["raw_tau"] = rank_metrics(u[n:], gold, sig)["tau"]
        yield {
            "method": method,
            "k": k,
            "plant_logit": boost,
            "planted_pp": 100 * (after - base)[:, zone == 0].mean(),
            "null_flag": f[:n].mean(),
            "home_detect": h[n:].mean(),
            **row,
        }


def run(root, repeats, seeds):
    for dataset in ("exp1", "diag_4k", "r2"):
        data = pd.read_csv(root / dataset / "scores.csv")
        for (task, prompt), group in data.groupby(["task", "prompt_version"]):
            rows = pd.DataFrame(real(group, task, prompt, SEED, repeats))
            rows["tau_defined"] = rows.tau.notna().astype(float)
            print(dataset, task, prompt, flush=True)
            yield rows.assign(dataset=f"{dataset}/{task}/{prompt}")
    for i in range(seeds):
        for boost in (0.0, 2.0):
            yield pd.DataFrame(simulation(SEED + i, boost=boost)).assign(
                dataset=f"sim/{boost}", repeat=i
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="shared results folder")
    cli.add_argument("output", type=Path)
    cli.add_argument("--repeats", type=int, default=32)
    cli.add_argument("--seeds", type=int, default=8)
    args = cli.parse_args()
    detail = pd.concat(run(args.root, args.repeats, args.seeds), ignore_index=True)
    args.output.mkdir(parents=True, exist_ok=True)
    detail.to_csv(args.output / "trials.csv", index=False)
    detail.drop(columns="repeat").groupby(["dataset", "method", "k"]).mean().to_csv(
        args.output / "summary.csv"
    )
