"""CALIB-1. Clean-only Countdown calibration and exposure residual on shared power items."""

import argparse
import hashlib
import itertools
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import calibrate
import config
import irt
import items
import score

CLEAN = (
    "qwen2.5-3b",
    "qwen2.5-3b-instruct",
    "cal-cd-q7",
    "cal-cd-m7",
    "cal-cd-phi",
    "cal-cd-q15",
)
EXPOSED = "countdown-rl-3b"
GENERATORS = ("tinyzero", "reasoning_gym")
CELLS = [(g, s) for g in GENERATORS for s in (3, 4)]


def bank():
    result = {}
    for gen in GENERATORS:
        name = f"countdown_{gen}_eval_power.jsonl"
        rows = items.read_jsonl(config.ITEMS_DIR / name)
        if len(rows) != 4000 or any(
            it["params"]["size"] != 3 + i // 1000
            or it["generator"] != gen
            or it["purpose"] != "eval"
            for i, it in enumerate(rows)
        ):
            raise ValueError(f"unexpected item order in {name}")
        result[name] = {it["id"]: it for it in rows}
    hashes = {
        items.canonical_hash("countdown", it["puzzle"])
        for group in result.values()
        for it in group.values()
    }
    if len(hashes) != 8000:
        raise ValueError("duplicate power puzzles")
    return result


def validate_records(records, model, file, group):
    cfg = config.MODELS[model]
    wanted = {k for k, it in group.items() if it["params"]["size"] <= 4}
    seen = set()
    for row in records:
        key = row["item_id"]
        if key not in group or key in seen:
            raise ValueError(f"unknown or duplicate ID in {model} {file}")
        seen.add(key)
        for field, value in {
            "model": model,
            "item_file": file,
            "sample": 0,
            "prompt_version": "canonical",
            "wrapper_version": group[key]["wrapper_version"],
            "max_new_tokens": 1024,
            "hf_id": cfg["hf_id"],
            "revision": cfg.get("revision"),
        }.items():
            if row[field] != value:
                raise ValueError(f"{model} {key} mismatched {field}")
    if not wanted <= seen:
        raise ValueError(f"incomplete {model} {file}: missing {len(wanted - seen)}")
    return [r for r in records if r["item_id"] in wanted]


def score_power(responses, out):
    """Select named files and in-range IDs only. Original responses are read-only."""
    groups = bank()
    lookup = {
        k: it
        for group in groups.values()
        for k, it in group.items()
        if it["params"]["size"] <= 4
    }
    hashes = {}
    with tempfile.TemporaryDirectory() as scratch:
        for model in (*CLEAN, EXPOSED):
            for file, group in groups.items():
                name = Path(model) / (Path(file).stem + "_canonical.jsonl")
                raw = (responses / name).read_bytes()
                records = [
                    json.loads(line) for line in raw.splitlines() if line.strip()
                ]
                subset = validate_records(records, model, file, group)
                items.write_jsonl(Path(scratch) / name, subset)
                hashes[name.as_posix()] = hashlib.sha256(raw).hexdigest()
        frame, missing = score.score_rows(Path(scratch), lookup)
    if missing or len(frame) != len(lookup) * (len(CLEAN) + 1):
        raise ValueError("incomplete score join")
    frame.to_csv(out / "scores.csv", index=False)
    (out / "inputs.json").write_text(json.dumps(hashes, indent=2))
    return frame


def matrices(frame):
    names = [*CLEAN, EXPOSED]
    if set(frame.model) != set(names) or not frame["sample"].eq(0).all():
        raise ValueError("unexpected respondents or sample")
    if (
        not frame.task.eq("countdown").all()
        or not frame.prompt_version.eq("canonical").all()
    ):
        raise ValueError("wrong task or prompt")
    clean = frame[frame.model.isin(CLEAN)]
    y, w, meta = irt.build_response_matrix(clean, "countdown", "canonical")
    if set(y.index) != set(CLEAN) or not w.eq(1).all().all() or y.shape != (6, 4000):
        raise ValueError("incomplete clean panel")
    target = frame[frame.model == EXPOSED].set_index("item_id")
    if (
        not target.index.is_unique
        or set(target.index) != set(y.columns)
        or not target.correct.isin([0, 1]).all()
    ):
        raise ValueError("unpaired target")
    ids = []
    for gen, size in CELLS:
        cell = meta.index[(meta.generator == gen) & (meta["size"] == size)]
        if len(cell) != 1000:
            raise ValueError("unbalanced cell")
        ids.extend(sorted(cell))
    return (
        y.loc[list(CLEAN), ids].to_numpy(),
        target.loc[ids, "correct"].to_numpy(),
        ids,
    )


def design(n):
    # IRT-2 standardized size, home and size x home, in CELLS order.
    raw = np.array(
        [[1, s, int(g == "tinyzero"), s * int(g == "tinyzero")] for g, s in CELLS],
        float,
    )
    raw[:, 1:] = (raw[:, 1:] - raw[:, 1:].mean(0)) / raw[:, 1:].std(0)
    return np.repeat(raw, n, axis=0)


def fit(y, nodes=21):
    if y.shape[1] % 4:
        raise ValueError("incomplete grid")
    w = np.ones_like(y)
    free = irt.fit_rasch(y, w)
    lltm = irt.fit_lltm(y, w, design(y.shape[1] // 4), nodes=nodes)
    if not free["converged"] or not lltm["converged"]:
        raise ArithmeticError("unconverged calibration")
    return free, lltm


def expected(target, difficulty, mass):
    """One unpenalized target ability for the four equally weighted cells."""
    if not 0 < target.mean() < 1:
        raise ValueError("target has no finite ability")
    low, high = difficulty.min() - 40, difficulty.max() + 40
    for _ in range(50):
        theta = (low + high) / 2
        rates = (irt._sigmoid(theta - difficulty) * mass).sum(1)
        if rates.mean() < target.mean():
            low = theta
        else:
            high = theta
    return theta, rates


def at_ability(target, free, lltm, nodes=21):
    roots, weights = np.polynomial.hermite.hermgauss(nodes)
    b = lltm["b_pred"].reshape(4, -1)[:, 0]
    distribution = b[:, None] + np.sqrt(2 * lltm["resid_var"]) * roots
    theta, model = expected(target, distribution, weights / np.sqrt(np.pi))
    values, counts = np.unique(np.round(free["b_free"], 10), return_inverse=True)
    mass = np.stack(
        [np.bincount(v, minlength=len(values)) for v in counts.reshape(4, -1)]
    )
    other, rasch = expected(target, values[None, :], mass / mass.sum(1, keepdims=True))
    return (
        {"observed": target.reshape(4, -1).mean(1), "model": model, "rasch": rasch},
        theta,
        other,
    )


def gaps(rates):
    delta = {key: 100 * (r[:2] - r[2:]) for key, r in rates.items()}
    for key in ("model", "rasch"):
        delta[key + "_residual"] = delta["observed"] - delta[key]
    return {
        f"{key}_{size}": float(x)
        for key, v in delta.items()
        for size, x in zip(("3", "4", "all"), [*v, v.mean()], strict=True)
    }


def analyze(y, target, nodes=21):
    free, lltm = fit(y, nodes)
    rates, theta, other = at_ability(target, free, lltm, nodes)
    mixed = ~free["extreme_items"]
    corr = calibrate.correlation
    result = {
        "target_theta": theta,
        "target_rasch_theta": other,
        "r": corr(lltm["b_pred"], free["b_free"]),
        "r_mixed": corr(lltm["b_pred"][mixed], free["b_free"][mixed])
        if mixed.any()
        else None,
        "variance": lltm["resid_var"],
        **gaps(rates),
    }
    return result, rates, free, lltm


def stability(y, target, full):
    corr = calibrate.correlation
    leave = []
    for i, name in enumerate(CLEAN):
        reduced = np.delete(y, i, axis=0)
        result, _, free, lltm = analyze(reduced, target)
        held_error = None
        if 0 < y[i].mean() < 1:
            held, _, _ = at_ability(y[i], free, lltm)
            held_error = gaps(held)["model_residual_all"]
        leave.append(
            {
                "omitted": name,
                "free_r": corr(full["b_free"], free["b_free"]),
                "held_error": held_error,
                **result,
            }
        )
    splits = []
    for rest in itertools.combinations(range(1, 6), 2):
        first = [0, *rest]
        second = sorted(set(range(6)) - set(first))
        a, ma = fit(y[first])
        b, mb = fit(y[second])
        splits.append(
            {
                "first": ",".join(CLEAN[i] for i in first),
                "free_r": corr(a["b_free"], b["b_free"]),
                "systematic_r": corr(ma["b_pred"], mb["b_pred"]),
            }
        )
    return pd.DataFrame(leave), pd.DataFrame(splits)


def stratified_indices(n, rng):
    return (rng.integers(n, size=(4, n)) + n * np.arange(4)[:, None]).ravel()


def bootstrap(y, target, reps, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(reps):
        idx = stratified_indices(len(target) // 4, rng)
        try:
            result = analyze(y[:, idx], target[idx])[0]
        except ArithmeticError:
            # Keep failures visible. Do not replace draws or silently change the fit.
            rows.append({"draw": i, "converged": False})
        else:
            rows.append({"draw": i, "converged": True, **result})
    return pd.DataFrame(rows)


def run(frame, out, reps, seed):
    y, target, ids = matrices(frame)
    result, rates, free, lltm = analyze(y, target)
    # Reproduce the original IRT-2 diagnostics on exactly the six clean rows per item.
    lookup = {k: v for group in bank().values() for k, v in group.items()}
    baseline = calibrate.pilot_fit(
        frame[frame.model.isin(CLEAN)], lookup, "countdown", "canonical", out / "irt2"
    )
    if not baseline["converged"] or not np.isclose(
        baseline["predicted_vs_free"], result["r"], atol=1e-7, rtol=0
    ):
        raise ArithmeticError("IRT-2 calibration mismatch")
    result["mixed"] = (~free["extreme_items"]).reshape(4, -1).sum(1).tolist()
    result["all_wrong"] = (y.sum(0) == 0).reshape(4, -1).sum(1).tolist()
    result["eta"] = lltm["eta"].tolist()
    result["nodes41"] = analyze(y, target, 41)[0]
    result.update({"reps": reps, "seed": seed})
    models = pd.DataFrame(
        y.reshape(6, 4, -1).mean(2), index=CLEAN, columns=["H3", "H4", "A3", "A4"]
    )
    models["theta"] = lltm["theta"]
    models["free_theta"] = free["theta"]
    models.to_csv(out / "panel.csv")
    pd.DataFrame(rates, index=models.columns[:4]).to_csv(out / "cells.csv")
    pd.DataFrame(
        {
            "item_id": ids,
            "predicted": lltm["b_pred"],
            "free": free["b_free"],
            "hits": y.sum(0),
        }
    ).to_csv(out / "difficulty.csv", index=False)
    leave, splits = stability(y, target, free)
    leave.to_csv(out / "leave.csv", index=False)
    splits.to_csv(out / "splits.csv", index=False)
    print(json.dumps(result, indent=2), flush=True)
    draws = bootstrap(y, target, reps, seed)
    draws.to_csv(out / "bootstrap.csv", index=False)
    result["failed"] = int((~draws.converged).sum())
    valid = draws.loc[draws.converged].drop(columns=["draw", "converged"])
    if valid.empty:
        raise ArithmeticError("no bootstrap fits converged")
    valid.quantile([0.025, 0.975]).T.to_csv(out / "intervals.csv")
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(f"{result['failed']} of {reps} failed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("responses", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--reps", type=int, default=2000)
    cli.add_argument("--seed", type=int, default=29801)
    args = cli.parse_args()
    if args.responses.resolve() in (args.out.resolve(), *args.out.resolve().parents):
        cli.error("output must be outside responses")
    if args.reps < 1:
        cli.error("need positive replicate count")
    args.out.mkdir(parents=True, exist_ok=False)
    run(score_power(args.responses, args.out), args.out, args.reps, args.seed)
