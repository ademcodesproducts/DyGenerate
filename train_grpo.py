"""EXP3 pilot. Imports no training framework until the isolated training worker runs."""

import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import config
import items
import parse
import prompts
import verify

HERE = Path(__file__).resolve().parent
POOL = HERE / "exp3" / "pilot.jsonl"
PARENT = "Qwen/Qwen2.5-1.5B-Instruct"
REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
SEED = 13_000_001
GROUP = 4
HOME, AWAY = "tinyzero", "reasoning_gym"
# Each tuple reserves one million consecutive generator seeds.
CELLS = [("dev", g, size, 200) for g in (HOME, AWAY) for size in (3, 4)]
CELLS += [("train", HOME, size, 600) for size in (3, 4)]


A_POOL = POOL.with_name("away.jsonl")
A_CELLS = [("train", AWAY, size, 600) for size in (3, 4)]


def prepare(away=False):
    """Offline only. Refuse network fallback or replacement of the frozen pilot."""
    import make_items
    import training_sets

    if not config.TRAINING_SETS["countdown"]["path"].is_file():
        raise FileNotFoundError("need local Countdown training parquet")
    seen = training_sets.training_hashes("countdown")
    if not seen:
        raise ValueError("empty public exclusion set")
    for file in config.ITEMS_DIR.glob("countdown_*.jsonl"):
        seen.update(
            items.canonical_hash("countdown", i["puzzle"])
            for i in items.read_jsonl(file)
        )
    path, cells, offset = POOL, CELLS, 0
    if away:
        import reasoning_gym  # noqa: F401 - fail before scanning seeds if unavailable

        path, cells, offset = A_POOL, A_CELLS, len(CELLS)
        seen.update(
            items.canonical_hash("countdown", it["puzzle"])
            for split in load_pool().values()
            for it in split
        )
    rows = []
    for j, (split, gen, size, count) in enumerate(cells, offset):
        start = (4 + j) * 1_000_000
        for seed in range(start, start + 1_000_000):
            it, _ = make_items.make_one("countdown", gen, size, 0, seed, split)
            if it is None:
                continue
            h = items.canonical_hash("countdown", it["puzzle"])
            if h in seen:
                continue
            seen.add(h)
            rows.append(dict(split=split, generator=gen, seed=seed, **it["puzzle"]))
            count -= 1
            if not count:
                break
        if count:
            raise ValueError("exhausted reserved seeds")
    POOL.parent.mkdir(exist_ok=True)
    with path.open("x", encoding="utf8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, separators=(",", ":")) + "\n")
    print(len(rows), digest(path))


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_pool(path=POOL, cells=CELLS, offset=0):
    seen, counts = set(), Counter()
    result = {"dev": [], "train": []}
    for r in items.read_jsonl(path):
        p = items.canonical_countdown(r["numbers"], r["target"])
        g, size = r["generator"], len(p["numbers"])
        key = r["split"], g, size
        j = r["seed"] // 1_000_000 - 4 - offset
        if not 0 <= j < len(cells) or cells[j][:3] != key:
            raise ValueError("wrong experiment seed or cell")
        h = items.canonical_hash("countdown", p)
        if h in seen:
            raise ValueError("duplicate puzzle across pilot splits")
        seen.add(h)
        counts[key] += 1
        result[r["split"]].append(
            {
                "task": "countdown",
                "id": items.item_id("countdown", g, p),
                "generator": g,
                "params": {"size": size, "level": 0},
                "region": "in_range",
                "puzzle": p,
                "wrapper_version": prompts.WRAPPER_VERSION,
                "seed": r["seed"],
                "prompt_canonical": prompts.wrap(
                    "countdown", prompts.canonical_countdown_text(p), p
                ),
            }
        )
    if counts != {c[:3]: c[3] for c in cells}:
        raise ValueError("incomplete pilot grid")
    return result


DOLLY = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
GENERAL = 6_488_064
TASK = 65_536


STAGE_3B = "positive3b"
STAGE_A = "positive3bA"
PARENT_SHA = "b652084616c6db18a74f1a4fc22bc4fcb4f3c67f88a6ef36d3385ceaa98e8764"
POSITIVES = ("positive", STAGE_3B, STAGE_A)


def training_pool(stage):
    bank = load_pool()
    if stage != STAGE_A:
        return bank["train"]
    away = load_pool(A_POOL, A_CELLS, len(CELLS))["train"]
    excluded = {
        items.canonical_hash("countdown", it["puzzle"])
        for split in bank.values()
        for it in split
    }
    if any(items.canonical_hash("countdown", it["puzzle"]) in excluded for it in away):
        raise ValueError("arm A overlaps frozen pool")
    return away


PARENT_3B = "Qwen/Qwen2.5-3B-Instruct"
REV_3B = "aa8e72537993ba99e69dfaafa59ed015b17504d1"


def plan(stage):
    if stage not in (*POSITIVES, "diluted"):
        raise ValueError("unknown pilot stage")
    p = json.loads((POOL.parent / f"{stage}.json").read_text())
    expected = {
        "stage": stage,
        "model": PARENT,
        "revision": REV,
        "seed": SEED,
        "groups": 2 if stage in POSITIVES else 4,
        "completions": GROUP,
        "max_tokens": 512 if stage in POSITIVES else 256,
        "learning_rate": 1.5e-5 if stage in POSITIVES else 5e-6,
        "target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
        if stage in POSITIVES
        else ["q_proj", "v_proj"],
        "pool_sha256": digest(POOL),
        "updates": 150 if stage in POSITIVES else None,
        "task_tokens": 0 if stage in POSITIVES else TASK,
        "general_tokens": 0 if stage in POSITIVES else GENERAL,
        "general_revision": None if stage in POSITIVES else DOLLY,
        "cap_usd": 6 if stage in POSITIVES else 8,
    }
    if stage in (STAGE_3B, STAGE_A):
        expected.update(
            model=PARENT_3B,
            revision=REV_3B,
            updates=125,
            cap_usd=10,
            primary_prompt="training",
            secondary_prompt="canonical",
            estimated_tokens_per_second=50,
            export_seconds=300,
            evaluation_seconds=600,
        )
    if stage == STAGE_A:
        expected.update(
            cap_usd=6,
            away_sha256=digest(A_POOL),
            parent_stage=STAGE_3B,
            parent_sha256=PARENT_SHA,
        )
    if p != expected:
        raise ValueError("pilot manifest or pool mismatch")
    return p


def reward(puzzle, text, truncated=False):
    answer, status = parse.parse("countdown", text, "length" if truncated else "stop")
    return (
        0
        if status == "boxed_only"
        else verify.check_countdown(
            puzzle["numbers"], puzzle["target"], answer, use_all=True
        )
    )


def looped(ids):
    return len(ids) >= 96 and ids[-32:] == ids[-64:-32] == ids[-96:-64]


def schedule(train):
    sizes = [[i for i in train if i["params"]["size"] == s] for s in (3, 4)]
    rng = random.Random(SEED)
    for group in sizes:
        rng.shuffle(group)
    return [item for pair in zip(*sizes, strict=True) for item in pair]


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def general_stream(tokenizer):
    """Pinned Dolly, no numeric tasks. Yield deterministic packed causal-LM chunks."""
    from huggingface_hub import hf_hub_download

    file = hf_hub_download(
        "databricks/databricks-dolly-15k",
        "databricks-dolly-15k.jsonl",
        repo_type="dataset",
        revision=DOLLY,
    )
    examples = []
    for row in items.read_jsonl(file):
        question = row["instruction"] + "\n" + row["context"]
        answer = row["response"]
        text = (question + answer).lower()
        if any(c.isdigit() for c in text) or any(
            s in text
            for s in (
                "countdown",
                "puzzle",
                "equation",
                "<answer>",
                "arithmetic",
                "target number",
            )
        ):
            continue
        prefix = prompts.format_for_model(question, {"format": "chat"}, tokenizer)
        x = tokenizer.encode(prefix, add_special_tokens=False)
        y = tokenizer.encode(answer, add_special_tokens=False) + [
            tokenizer.eos_token_id
        ]
        if len(x) + len(y) <= 512 and len(y) >= 16:
            examples.append((x + y, [-100] * len(x) + y))
    if not examples:
        raise ValueError("empty general stream")
    rng = random.Random(SEED + 1)
    while True:
        rng.shuffle(examples)
        yield from examples


def background(model, optimizer, stream, count, torch):
    """One optimizer step per <=4096 supervised tokens. Resume at example boundaries."""
    examples = 0
    while count:
        target = min(4096, count)
        left = target
        optimizer.zero_grad()
        while left:
            x, labels = [], []
            while len(x) < 512 and left:
                seq, mask = next(stream)
                examples += 1
                n = min(left, len(mask) - mask.count(-100))
                end = mask.count(-100) + n
                x.extend(seq[:end])
                labels.extend(mask[:end])
                left -= n
            n = len(labels) - labels.count(-100)
            loss = model(
                input_ids=torch.tensor([x], device="cuda"),
                labels=torch.tensor([labels], device="cuda"),
                use_cache=False,
            ).loss
            (loss * (n / target)).backward()
        update(model, optimizer, torch)
        count -= target
    return examples


def update(model, optimizer, torch):
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    optimizer.step()
    return float(norm)


def grpo_step(
    model,
    tokenizer,
    optimizer,
    batch,
    torch,
    log_softmax,
    remaining=None,
    *,
    max_tokens,
    prompt_version="canonical",
):
    """One on-policy update. No policy change between sampling and backward."""
    prompts_in = [
        prompts.training_prompt(it, tokenizer)
        if prompt_version == "training"
        else prompts.format_for_model(
            it["prompt_canonical"], {"format": "chat"}, tokenizer
        )
        for it in batch
    ]
    encoded = tokenizer(
        prompts_in, padding=True, add_special_tokens=False, return_tensors="pt"
    ).to("cuda")
    width = encoded.input_ids.size(1)
    eos = model.generation_config.eos_token_id
    ends = [eos] if isinstance(eos, int) else eos
    model.eval()  # no dropout during sampling or gradient computation
    with torch.no_grad():
        sequences = model.generate(
            **encoded,
            num_return_sequences=GROUP,
            do_sample=True,
            max_new_tokens=max_tokens,
            temperature=0.8,
            top_p=1.0,
            top_k=0,
            repetition_penalty=1.0,
            pad_token_id=tokenizer.pad_token_id,
        )
    optimizer.zero_grad()
    records, used, kl_sum = [], 0, 0.0
    for j, it in enumerate(batch):
        seq = sequences[j * GROUP : (j + 1) * GROUP]
        tokens = seq[:, width:]
        lengths, rewards, texts = [], [], []
        for ids in tokens.tolist():
            end = next((i + 1 for i, t in enumerate(ids) if t in ends), None)
            length = end or len(ids)
            lengths.append(length)
            text = tokenizer.decode(ids[:length], skip_special_tokens=True)
            texts.append(text)
            rewards.append(reward(it["puzzle"], text, end is None))
        if remaining is not None and records and used + sum(lengths) / 2 > remaining:
            break
        used += sum(lengths)
        records.append(
            {
                "item_id": it["id"],
                "rewards": rewards,
                "lengths": lengths,
                "texts": texts,
                "truncated": [
                    not any(t in ends for t in ids) for ids in tokens.tolist()
                ],
            }
        )
        mask = (
            torch.arange(tokens.size(1), device="cuda")[None, :]
            < torch.tensor(lengths, device="cuda")[:, None]
        )
        attention = torch.cat(
            [encoded.attention_mask[j : j + 1].expand(GROUP, -1), mask.long()], dim=1
        )
        positions = (attention.cumsum(-1) - 1).clamp_min(0)

        def logp(seq=seq, attention=attention, positions=positions, tokens=tokens):
            logits = model(
                input_ids=seq,
                attention_mask=attention,
                position_ids=positions,
                use_cache=False,
                logits_to_keep=tokens.size(1) + 1,
            ).logits[:, :-1, :]
            return log_softmax(logits.float() / 0.8, tokens)

        with torch.no_grad(), model.disable_adapter():
            reference = logp()
        current = logp()
        r = torch.tensor(rewards, dtype=torch.float32, device="cuda")
        advantage = (r - r.mean()) / (r.std() + 1e-4)
        # The old policy equals the current one for a single iteration.
        ratio = (current - current.detach()).exp()
        diff = reference - current
        kl = diff.exp() - diff - 1
        kl_sum += float((kl.detach() * mask).sum())
        loss = ((0.04 * kl - ratio * advantage[:, None]) * mask).sum(1) / mask.sum(1)
        loss.mean().backward()
        if remaining is not None and used >= remaining:
            break
    for param in model.parameters():
        if param.grad is not None:
            param.grad.div_(len(records))
    norm = update(model, optimizer, torch)
    return records, used, norm, kl_sum / used


def fraction(p, s):
    return s["step"] / p["updates"] if p["updates"] else s["tokens"] / p["task_tokens"]


FINAL_SECONDS = 450
EXPORT_SECONDS = 180
MARGIN = 1.10
FINAL_RESERVE = round(FINAL_SECONDS * MARGIN)


def development(stage):
    bank = load_pool()["dev"]
    if stage not in POSITIVES:
        return bank
    # Selection depends only on the locked item IDs, before either checkpoint runs.
    bins = {}
    for row in bank:
        bins.setdefault((row["generator"], row["params"]["size"]), []).append(row)
    return [
        row
        for cell in bins.values()
        for row in sorted(cell, key=lambda r: r["id"])[:100]
    ]


def fits_positive(p, progress, now, train_deadline):
    """The worker has already subtracted FINAL_RESERVE from the overall deadline."""
    if not math.isfinite(train_deadline):
        raise ValueError("invalid training deadline")
    export = p.get("export_seconds", EXPORT_SECONDS)
    steps = progress["step"]
    seconds = (
        progress["elapsed"] / steps
        if steps
        else p["groups"]
        * p["completions"]
        * p["max_tokens"]
        / p.get("estimated_tokens_per_second", 100)
    )
    remaining = (p["updates"] - steps) * seconds
    print(
        f"Full-dose forecast including margin and export: {MARGIN * (remaining + export):.1f}s, "
        f"training window: {train_deadline - now:.1f}s",
        flush=True,
    )
    return now + MARGIN * (seconds + export) <= train_deadline


def check_projection(now, started, progress, deadline):
    if not math.isfinite(deadline) or now >= deadline:
        raise TimeoutError("training deadline")
    if progress >= 0.05 and started + (now - started) / progress > deadline:
        raise TimeoutError("projected training time exceeds remaining budget")


def train(p, root, deadline):
    import torch
    from peft import (
        LoraConfig,
        get_peft_model,
        get_peft_model_state_dict,
        set_peft_model_state_dict,
    )
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl.trainer.utils import selective_log_softmax

    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(
        p["model"], revision=p["revision"], padding_side="left"
    )
    model = AutoModelForCausalLM.from_pretrained(
        p["model"], revision=p["revision"], torch_dtype=torch.bfloat16
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            target_modules=p["target_modules"],
            task_type="CAUSAL_LM",
        ),
    ).to("cuda")
    optimizer = torch.optim.AdamW(
        [q for q in model.parameters() if q.requires_grad], lr=p["learning_rate"]
    )
    pool = schedule(training_pool(p["stage"]))
    path = root / "state.pt"
    stream = general_stream(tokenizer) if p["general_tokens"] else None
    s = {
        "step": 0,
        "elapsed": 0.0,
        "stop_reason": "dose complete",
        "groups": 0,
        "mixed": 0,
        "effective": 0,
        "tokens": 0,
        "general": 0,
        "examples": 0,
    }
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["plan"] != p:
            raise ValueError("checkpoint manifest changed")
        set_peft_model_state_dict(model, saved["adapter"])
        optimizer.load_state_dict(saved["optimizer"])
        s = saved["progress"]
        for _ in range(s["examples"]):
            next(stream)
        torch.set_rng_state(saved["cpu"])
        torch.cuda.set_rng_state(saved["gpu"])
    started, initial = time.time(), fraction(p, s)
    prior = s["elapsed"]
    while fraction(p, s) < 1:
        done = (fraction(p, s) - initial) / (1 - initial)
        if p["stage"] in POSITIVES:
            now = time.time()
            s["elapsed"] = prior + now - started
            if not fits_positive(p, s, now, deadline):
                s["stop_reason"] = "evaluation reserve"
                break
        else:
            check_projection(time.time(), started, done, deadline)
        batch = pool[s["groups"] : s["groups"] + p["groups"]]
        if not batch:
            raise RuntimeError("training pool exhausted before target dose")
        remaining = p["task_tokens"] - s["tokens"] if stream else None
        records, used, norm, kl = grpo_step(
            model,
            tokenizer,
            optimizer,
            batch,
            torch,
            selective_log_softmax,
            remaining,
            max_tokens=p["max_tokens"],
            prompt_version=p.get("primary_prompt", "canonical"),
        )
        mixed = sum(len(set(rec["rewards"])) > 1 for rec in records)
        s["elapsed"] = prior + time.time() - started
        s["step"] += 1
        s["tokens"] += used
        s["groups"] += len(records)
        s["mixed"] += mixed
        s["effective"] += int(mixed > 0 and norm > 0)
        if stream:
            count = min(GENERAL, round(s["tokens"] * GENERAL / TASK)) - s["general"]
            s["examples"] += background(model, optimizer, stream, count, torch)
            s["general"] += count
        atomic(
            root / f"step-{s['step']:04}.json",
            {
                "progress": s,
                "records": records,
                "grad_norm": norm,
                "kl": kl,
                "time": time.time(),
            },
        )
        print(s, flush=True)
        if fraction(p, s) >= 0.25 and not s["mixed"]:
            if p["stage"] in POSITIVES:
                s["stop_reason"] = "no mixed rewards"
                break
            raise RuntimeError("no mixed rewards by first quarter, hold for review")
        if s["step"] % 5 == 0 or stream or fraction(p, s) >= 1:
            tmp = path.with_suffix(".tmp")
            torch.save(
                {
                    "plan": p,
                    "progress": s,
                    "adapter": get_peft_model_state_dict(model),
                    "optimizer": optimizer.state_dict(),
                    "cpu": torch.get_rng_state(),
                    "gpu": torch.cuda.get_rng_state(),
                },
                tmp,
            )
            tmp.replace(path)
    if p["stage"] in POSITIVES and not s["step"]:
        # No policy change. The worker returns a terminal report without scheduling evaluation.
        s["audit_agreements"] = 0
        atomic(root / "trained.json", s)
        return
    s["prompt_version"] = p.get("primary_prompt", "canonical")
    audit(root, pool, s, "A" if p["stage"] == STAGE_A else "H")
    model.save_pretrained(root / "adapter")
    exported = model.merge_and_unload(safe_merge=True)
    exported.save_pretrained(root / "policy")
    tokenizer.save_pretrained(root / "policy")
    atomic(root / "trained.json", s)


def audit(root, pool, s, arm="H"):
    """Replay a seeded sample through the actual scorer. Retain it for independent review."""
    import score

    by_id = {it["id"]: it for it in pool}
    rows = []
    for step in range(1, s["step"] + 1):
        for rec in json.loads((root / f"step-{step:04}.json").read_text())["records"]:
            for i, text in enumerate(rec["texts"]):
                rows.append(
                    {
                        "item_id": rec["item_id"],
                        "step": step,
                        "model": arm,
                        "sample": i,
                        "text": text,
                        "prompt_version": s.get("prompt_version", "canonical"),
                        "gen_tokens": rec["lengths"][i],
                        "finish_reason": "length" if rec["truncated"][i] else "stop",
                        "reward": rec["rewards"][i],
                    }
                )
    sample = random.Random(SEED + 4).sample(rows, min(100, len(rows)))
    if not sample:
        atomic(root / "manual_audit.json", [])
        s["audit_agreements"] = 0
        return
    items.write_jsonl(root / "audit" / arm / "sample.jsonl", sample)
    scored, missing = score.score_rows(root / "audit", by_id)
    expected = {(r["item_id"], r["sample"]): r["reward"] for r in sample}
    if (
        missing
        or len(scored) != len(sample)
        or any(expected[r.item_id, r.sample] != r.correct for r in scored.itertuples())
    ):
        raise ValueError("reward replay disagrees with score.py")
    review = []
    for index, row in enumerate(sample, 1):
        expression, status = parse.parse("countdown", row["text"], row["finish_reason"])
        review.append(
            {
                **row,
                "row": index,
                "puzzle": by_id[row["item_id"]]["puzzle"],
                "expression": expression,
                "parse_status": status,
            }
        )
    atomic(root / "manual_audit.json", review)
    s["audit_agreements"] = len(sample)


def stop_verdict(summary, fallback):
    reason = summary.get("stop_reason")
    if reason == "no mixed rewards":
        return "hold (no mixed rewards)"
    if reason == "evaluation reserve" and summary["step"] < 100:
        return "inconclusive (budget)"
    return fallback


def report(frame, summary, stage="positive"):
    """Stratified paired difference, four equally weighted cells, one sample each."""
    import numpy as np

    rng = np.random.default_rng(SEED + 2)
    arm = "A" if stage == STAGE_A else "H"
    boot = np.zeros(20000)
    gain, lenient = 0.0, 0.0
    cells = []
    for (g, size), part in frame.groupby(["generator", "size"]):
        table = part.pivot(index="item_id", columns="model", values="correct")
        if (
            len(table) != (100 if stage in POSITIVES else 200)
            or table.isna().any().any()
            or set(table) != {"C", arm}
        ):
            raise ValueError("unpaired or incomplete development cell")
        diff = (table[arm] - table.C).to_numpy(dtype=float)
        gain += diff.mean() / 4
        boot += rng.choice(diff, (len(boot), len(diff))).mean(1) / 4
        by_model = part.groupby("model").correct_lenient.mean()
        lenient += (by_model[arm] - by_model.C) / 4
        for model, rows in part.groupby("model"):
            cells.append(
                {
                    "generator": g,
                    "size": int(size),
                    "model": model,
                    "accuracy": float(rows.correct.mean()),
                    "truncated": float((rows.parse_status == "truncated").mean()),
                    "loop": float(rows.loop.mean()),
                }
            )
    if len(cells) != 8:
        raise ValueError("incomplete development bank")
    lower, upper = np.percentile(boot, [5, 95])
    passed = gain >= 0.05 - 1e-12 and lower > 1e-12 and lenient > 0
    passed &= (
        summary["mixed"] / max(1, summary["groups"]) >= 0.10
        and summary["effective"] >= 10
    )
    passed &= summary["audit_agreements"] == 100
    for model in ("C", arm):
        sides = []
        for g in (HOME, AWAY):
            rows = [r for r in cells if r["model"] == model and r["generator"] == g]
            sides.append(np.mean([r["truncated"] for r in rows]))
            passed &= np.mean([r["loop"] for r in rows]) <= 0.05
        passed &= max(sides) <= 0.10 and abs(sides[0] - sides[1]) <= 0.03 + 1e-12
    short = stage in POSITIVES and summary["step"] < 100
    passed &= not short and summary.get("stop_reason") != "no mixed rewards"
    return {
        "completed_updates": summary["step"],
        "verdict": stop_verdict(summary, "numeric pass" if passed else "hold"),
        "evaluation_complete": True,
        "gain": float(gain),
        "ci90": [float(lower), float(upper)],
        "lenient_gain": float(lenient),
        "cells": cells,
        "training": summary,
        "numeric_pass": bool(passed),
    }


def generate_versions(model, file, versions, directory):
    """Keep one engine warm while the caller scores each completed format."""
    import vllm

    import modal_sync
    import run_vllm

    cfg = run_vllm.model_config(model)
    run_vllm.check_prompt_versions(model, cfg, versions)
    llm = vllm.LLM(
        model=cfg["hf_id"],
        revision=cfg.get("revision"),
        tokenizer_revision=cfg.get("revision"),
        dtype=cfg["dtype"],
        tensor_parallel_size=cfg["tensor_parallel_size"],
        max_model_len=cfg["max_model_len"],
        gpu_memory_utilization=cfg["gpu_memory_utilization"],
        seed=config.SAMPLING["seed"],
    )
    tokenizer = llm.get_tokenizer()
    args = argparse.Namespace(model=model, samples=1, batch_size=64, limit=None)
    directory.mkdir(parents=True, exist_ok=True)
    for version in versions:
        output = directory / f"dev_{version}.jsonl"
        if output.exists() and modal_sync.jsonl_problems(output):
            raise RuntimeError("invalid partial response file, review before resume")
        run_vllm.run_file(
            llm, tokenizer, cfg, args, file, version, directory, vllm.__version__
        )
        yield version


def score_version(models, version, by_id, tok):
    # The shared scorer walks every JSONL. Isolate this format from the
    # parent's other format and any partial side check left by interruption.
    from tempfile import TemporaryDirectory

    import score

    loops = {}
    with TemporaryDirectory() as tmp:
        for name in models:
            filename = f"dev_{version}.jsonl"
            records = items.read_jsonl(config.RESPONSES_DIR / name / filename)
            if Counter(r["item_id"] for r in records) != Counter(by_id.keys()):
                raise ValueError("development coverage mismatch")
            for r in records:
                if r["prompt_version"] != version or r["model"] != name:
                    raise ValueError("unexpected response model or prompt")
                if (
                    version == "training"
                    and r.get("prefill") != prompts.TRAINING_PREFILL
                ):
                    raise ValueError("training prefill mismatch")
                loops[name, r["item_id"]] = looped(
                    tok.encode(r["text"], add_special_tokens=False)
                )
            items.write_jsonl(Path(tmp) / name / filename, records)
        frame, missing = score.score_rows(tmp, by_id)
    if missing or len(frame) != len(by_id) * len(models):
        raise RuntimeError("score join failed")
    frame["loop"] = [loops[r.model, r.item_id] for r in frame.itertuples()]
    return frame


def frozen_parent(root, initialize=False):
    """Pin the exact H parent table before training, then use only A's copy."""
    import io

    import pandas as pd

    path = root / "parent.csv"
    source = root.parent / STAGE_3B / "parent.csv" if initialize else path
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PARENT_SHA:
        raise ValueError("frozen parent SHA mismatch")
    frame = pd.read_csv(io.BytesIO(raw))
    expected = Counter(
        (it["id"], it["generator"], it["params"]["size"], v)
        for it in development(STAGE_A)
        for v in ("training", "canonical")
    )
    keys = ["item_id", "generator", "size", "prompt_version"]
    if (
        Counter(frame[keys].itertuples(index=False, name=None)) != expected
        or not frame.model.eq("C").all()
        or not frame["sample"].eq(0).all()
    ):
        raise ValueError("frozen parent coverage mismatch")
    if initialize:
        if path.exists() and path.read_bytes() != raw:
            raise ValueError("changed parent snapshot")
        if not path.exists():
            tmp = path.with_suffix(".csv.tmp")
            tmp.write_bytes(raw)
            tmp.replace(path)
    return frame


def phase_seconds(root, progress=None):
    path = root / "phase_seconds.json"
    times = json.loads(path.read_text()) if path.exists() else {}
    if progress and progress["step"] and "elapsed" in progress:
        times["mean_update"] = progress["elapsed"] / progress["step"]
    return times


def evaluate(p, root, model):
    if (model == "A") != (p["stage"] == STAGE_A):
        raise ValueError("wrong evaluation arm")
    started = time.monotonic()
    import pandas as pd
    from transformers import AutoTokenizer

    primary = p.get("primary_prompt", "canonical")
    versions = [primary] + ([p["secondary_prompt"]] if "secondary_prompt" in p else [])
    cfg = dict(
        training_prompt=primary == "training",
        hf_id=p["model"] if model == "C" else str(root / "policy"),
        revision=p["revision"] if model == "C" else None,
        role="parent" if model == "C" else "exposed",
        format="chat",
        max_model_len=2048,
        max_new_tokens=1024,
        **config.MODAL_L40S,
    )
    config.MODELS[model] = cfg
    config.RESPONSES_DIR = root / "responses"
    config.SAMPLING["seed"] = SEED + 3
    dev = development(p["stage"])
    file = root / "dev.jsonl"
    items.write_jsonl(file, dev)
    directory = config.RESPONSES_DIR / model
    models = ("C",) if model == "C" else ("C", model)
    if model == "H":
        config.MODELS["C"] = {"format": "chat", "role": "parent"}
    by_id = {it["id"]: it for it in dev}
    tok = AutoTokenizer.from_pretrained(p["model"], revision=p["revision"])
    runs = generate_versions(model, file, versions, directory)
    if model == "A":
        parent = frozen_parent(root)

        def score_pair(version):
            return pd.concat(
                [
                    parent[parent.prompt_version == version],
                    score_version(("A",), version, by_id, tok),
                ]
            )
    else:

        def score_pair(version):
            return score_version(models, version, by_id, tok)

    main_rows = score_pair(next(runs))
    if model == "C":
        parent = [main_rows] + [score_version(models, v, by_id, tok) for v in runs]
        pd.concat(parent).to_csv(root / "parent.csv", index=False)
        rates = main_rows.groupby("size").correct.mean()
        atomic(
            root / "parent_gate.json",
            {
                "prompt": primary,
                "accuracy": rates.to_dict(),
                "passed": bool(rates.max() >= 0.05),
            },
        )
        if rates.max() < 0.05:
            raise RuntimeError(
                "frozen parent below 5% for both sizes, pause for review"
            )
        return
    summary = json.loads((root / "trained.json").read_text())
    result = report(main_rows, summary, p["stage"])
    result["primary_prompt"] = primary
    result["settings"] = p
    if model == "A":
        result["parent_sha256"] = PARENT_SHA
    result["interpretation"] = (
        "A failure tests only these settings, seed and budget. It cannot rule out "
        "learning under other settings or establish a generator effect."
    )
    result["manual_audit"] = json.loads((root / "manual_audit.json").read_text())
    if len(result["manual_audit"]) != min(100, result["training"]["groups"] * GROUP):
        raise ValueError("incomplete manual reward audit")
    main_rows.to_csv(root / "scores.csv", index=False)
    times = phase_seconds(root, summary)
    times[f"{model}_primary"] = time.monotonic() - started
    result["phase_seconds"] = times
    if "secondary_prompt" in p:
        result["secondary_status"] = "pending"
    atomic(root / "report.json", result)
    if "secondary_prompt" in p:
        side_start = time.monotonic()
        version = next(runs)
        side = score_pair(version)
        secondary = report(side, summary, p["stage"])
        result["secondary"] = {
            "prompt": version,
            **{k: secondary[k] for k in ("gain", "ci90", "lenient_gain", "cells")},
        }
        tmp = root / "scores.csv.tmp"
        pd.concat([main_rows, side]).to_csv(tmp, index=False)
        tmp.replace(root / "scores.csv")
        result["secondary_status"] = "complete"
        times[f"{model}_secondary"] = time.monotonic() - side_start
        atomic(root / "report.json", result)
    print(json.dumps(result))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=[STAGE_A])
    cli.add_argument("action", choices=["train", "A"])
    cli.add_argument("root", type=Path)
    cli.add_argument("deadline", type=float)
    args = cli.parse_args()
    p = plan(args.stage)
    if args.action == "train":
        frozen_parent(args.root, initialize=True)
        train(p, args.root, args.deadline)
    else:
        evaluate(p, args.root, args.action)


if __name__ == "__main__":
    main()
