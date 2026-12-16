"""Runs one model over one or more item files with vLLM and saves every raw output.

    python run_vllm.py --model qwen2.5-7b-instruct --items items/futoshiki_*_eval_smoke.jsonl --prompt canonical

Same script on Kaggle (T4 x2), on the RTX 4060 (inside WSL2) and on Modal (modal_app.py, --machine modal_l40s).
Output goes to responses/<model>/<item file stem>_<prompt version>.jsonl, appended after every batch;
rerunning the same command skips items that already have all their samples (Kaggle sessions end after 12 hours).
--prompt takes one or more versions, so one model load serves both.
"""

import argparse
import hashlib
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import config
import items
import prompts


def request_seed(item_id, base_seed):
    """A per-item seed, so a resumed run samples the same way as an uninterrupted one."""
    return (int(hashlib.sha256(item_id.encode()).hexdigest()[:8], 16) + base_seed) % (
        2**31
    )


# Base models get the plain frame (prompts.PLAIN_FRAME), which ends "\nUser: ...\nAssistant:". Without a stop
# string they keep writing invented "User:" turns until max_new_tokens. Chat models stop at their own end token.
PLAIN_STOP = ["\nUser:"]


# Prompt versions only some models may take: version -> the config.MODELS flag that allows it. They are never defaults.
MODEL_SPECIFIC_PROMPTS = {"training": "training_prompt"}
# Prompt versions for one task only: version -> task. Every model of that task may take them. Never defaults.
TASK_SPECIFIC_PROMPTS = {"synlogic": "futoshiki"}


# Response sub-folders outside the main analysis: subdir -> the folder its item files must come from. Responses of
# a sub-folder go to responses/<subdir>/<model>/, which score.py (responses/*/*.jsonl) never reads.
RESPONSES_SUBDIRS = {"repro_synlogic": "repro"}  # GEN-8 R1: SynLogic-Easy validation (repro_synlogic.py)


def check_responses_subdir(subdir, item_files):
    """A sub-folder takes only its own item files, and its item files never go to the main responses folder."""
    if subdir and subdir not in RESPONSES_SUBDIRS:
        raise ValueError(f"unknown responses subdir {subdir}; choose from {sorted(RESPONSES_SUBDIRS)}")
    for f in item_files:
        folder = Path(f).parent.name
        if subdir and folder != RESPONSES_SUBDIRS[subdir]:
            raise ValueError(f"{f}: responses subdir {subdir} takes only item files from {RESPONSES_SUBDIRS[subdir]}/")
        if not subdir and folder in RESPONSES_SUBDIRS.values():
            raise ValueError(f"{f}: files from {folder}/ need --responses-subdir (they stay out of the main analysis)")


def responses_folder(model, subdir=""):
    """The folder of a run's response files, relative to config.RESPONSES_DIR."""
    return f"{subdir}/{model}" if subdir else model


def default_prompt_versions():
    """The shared versions every model takes: native and canonical."""
    return [p for p in config.PROMPT_VERSIONS if p not in MODEL_SPECIFIC_PROMPTS and p not in TASK_SPECIFIC_PROMPTS]


def check_prompt_versions(model, cfg, versions):
    """Raises ValueError for an unknown version, or a model-specific one the model is not flagged for."""
    for p in versions:
        if p not in config.PROMPT_VERSIONS:
            raise ValueError(f"unknown prompt version {p}")
        flag = MODEL_SPECIFIC_PROMPTS.get(p)
        if flag and cfg.get(flag) is not True:  # strictly True: a string such as "False" does not enable it
            raise ValueError(f"prompt version {p} is only for models with {flag!r}: True in config.MODELS, not {model}")
        task = TASK_SPECIFIC_PROMPTS.get(p)
        if task and cfg["task"] != task:
            raise ValueError(f"prompt version {p} is only for {task} models, not {model} ({cfg['task']})")


def prompt_text(item, prompt_version, cfg, tokenizer):
    """The exact text the model sees, and the assistant prefill it ends with (None if none)."""
    if prompt_version == "training":
        return prompts.training_prompt(item, tokenizer), prompts.TRAINING_PREFILL
    if prompt_version == "synlogic":  # the same user message for every Futoshiki model, in the model's own format
        return prompts.format_for_model(prompts.synlogic_prompt(item), cfg, tokenizer), None
    return prompts.format_for_model(item[f"prompt_{prompt_version}"], cfg, tokenizer), None


def wrapper_version(item, prompt_version):
    """The shared wrapper's version, or that of the run-time prompt for "training" and "synlogic"."""
    if prompt_version == "training":
        return prompts.TRAINING_WRAPPER_VERSION
    if prompt_version == "synlogic":
        return prompts.SYNLOGIC_WRAPPER_VERSION
    return item.get("wrapper_version")


def stop_strings(cfg):
    return list(PLAIN_STOP) if cfg["format"] == "plain" else []


def model_config(model, machine=None, max_model_len=None):
    """The registry entry for a model, with a machine profile swapped in when one is named."""
    cfg = dict(config.MODELS[model])
    limit = None
    if machine:
        profile = dict(config.MACHINES[machine])
        limit = profile.pop("max_model_len_limit", None)
        cfg.update(profile)
    if max_model_len:
        cfg["max_model_len"] = max_model_len
    if limit and cfg["max_model_len"] > limit:
        raise ValueError(
            f"{model}: max_model_len {cfg['max_model_len']} is over {machine}'s limit {limit}"
        )
    return cfg


def sampling_kwargs(cfg, item_id, samples, prompt_len):
    """Arguments for vllm.SamplingParams, kept free of vllm so they can be tested anywhere."""
    return {
        "n": samples,
        "temperature": config.SAMPLING["temperature"],
        "top_p": config.SAMPLING["top_p"],
        "max_tokens": min(cfg["max_new_tokens"], cfg["max_model_len"] - prompt_len - 8),
        "seed": request_seed(item_id, config.SAMPLING["seed"]),
        "stop": stop_strings(cfg),
    }


_SECRET_WORDS = ("KEY", "TOKEN", "SECRET", "PASSWORD")


def vllm_env(environ=None):
    """The VLLM_* settings of this process (for run_log.jsonl), without anything that looks like a secret."""
    environ = os.environ if environ is None else environ
    return {
        k: v
        for k, v in sorted(environ.items())
        if k.startswith("VLLM_") and not any(w in k for w in _SECRET_WORDS)
    }


def done_ids(path, samples):
    if not path.exists():
        return set()
    counts = {}
    for rec in items.read_jsonl(path):
        counts[rec["item_id"]] = counts.get(rec["item_id"], 0) + 1
    return {i for i, c in counts.items() if c >= samples}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", required=True, choices=list(config.MODELS))
    ap.add_argument("--items", required=True, nargs="+")
    ap.add_argument("--prompt", required=True, nargs="+", choices=config.PROMPT_VERSIONS)
    ap.add_argument(
        "--samples", type=int, default=None, help="default: from the item file's size"
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="only the first N items per file (smoke tests)",
    )
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="override the registry, e.g. if it does not fit",
    )
    ap.add_argument(
        "--machine",
        default=None,
        choices=list(config.MACHINES),
        help="machine profile to use instead of the registry's (dtype, tensor parallel size)",
    )
    ap.add_argument(
        "--responses-subdir",
        default="",
        help=f"write to responses/<subdir>/<model>/, outside the main analysis: one of {sorted(RESPONSES_SUBDIRS)}",
    )
    args = ap.parse_args()

    cfg = model_config(args.model, args.machine, args.max_model_len)
    try:  # before vLLM is even imported
        check_prompt_versions(args.model, cfg, args.prompt)
        check_responses_subdir(args.responses_subdir, args.items)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None

    import vllm
    from vllm import LLM

    llm = LLM(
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
    out_dir = config.RESPONSES_DIR / responses_folder(args.model, args.responses_subdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for prompt_version in args.prompt:
        for item_file in args.items:
            run_file(llm, tokenizer, cfg, args, Path(item_file), prompt_version, out_dir, vllm.__version__)


def run_file(llm, tokenizer, cfg, args, item_file, prompt_version, out_dir, vllm_version):
    """One item file under one prompt version: generate what is missing, append it, log the run."""
    from vllm import SamplingParams

    size_name = item_file.stem.rsplit("_", 1)[-1]
    samples = args.samples or config.ITEM_COUNTS.get(size_name, {"samples": 1})["samples"]
    file_items = items.read_jsonl(item_file)
    if args.limit:
        file_items = file_items[: args.limit]
    out_path = out_dir / f"{item_file.stem}_{prompt_version}.jsonl"
    skip = done_ids(out_path, samples)
    todo = [it for it in file_items if it["id"] not in skip]
    stop = stop_strings(cfg)
    print(
        f"{out_path.name}: {len(todo)} items to run ({len(skip)} already done), {samples} samples each, stop={stop}"
    )

    t0, gen_tokens, truncated, printed = time.time(), 0, 0, 0
    for b in range(0, len(todo), args.batch_size):
        batch = todo[b : b + args.batch_size]
        texts, kwargs = [], []
        for it in batch:
            text, prefill = prompt_text(it, prompt_version, cfg, tokenizer)
            prompt_len = len(tokenizer(text, add_special_tokens=False)["input_ids"])
            texts.append(text)
            kwargs.append(sampling_kwargs(cfg, it["id"], samples, prompt_len))
        outputs = llm.generate(texts, [SamplingParams(**kw) for kw in kwargs])
        with open(out_path, "a", encoding="utf-8") as f:
            for it, res, kw in zip(batch, outputs, kwargs):
                for k, o in enumerate(res.outputs):
                    rec = {
                        "item_id": it["id"],
                        "model": args.model,
                        "hf_id": cfg["hf_id"],
                        "revision": cfg.get("revision"),
                        "prompt_version": prompt_version,
                        "wrapper_version": wrapper_version(it, prompt_version),
                        "item_file": item_file.name,
                        "sample": k,
                        "text": o.text,
                        "finish_reason": o.finish_reason,
                        "gen_tokens": len(o.token_ids),
                        "max_new_tokens": kw["max_tokens"],
                        "stop": kw["stop"],
                        "machine": cfg["machine"],
                        "dtype": cfg["dtype"],
                        "vllm": vllm_version,
                    }
                    if prefill is not None:  # text holds only the generated tokens, after the prefill
                        rec["prefill"] = prefill
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    gen_tokens += rec["gen_tokens"]
                    truncated += o.finish_reason == "length"
                    if printed < 2:  # catch garbage output (fp16 on T4) early
                        print(f"--- first outputs [{it['id']}] finish={o.finish_reason}\n{o.text}\n---")
                        printed += 1
        print(
            f"  {min(b + args.batch_size, len(todo))}/{len(todo)} items, "
            f"{gen_tokens / max(time.time() - t0, 1e-9):.0f} tok/s, {truncated} truncated"
        )

    seconds = time.time() - t0
    log = {
        "time": datetime.now(UTC).isoformat(),
        "model": args.model,
        "hf_id": cfg["hf_id"],
        "item_file": item_file.name,
        "prompt_version": prompt_version,
        "items": len(todo),
        "samples": samples,
        "seconds": round(seconds, 1),
        "gen_tokens": gen_tokens,
        "tokens_per_second": round(gen_tokens / seconds, 1) if seconds > 0 else None,
        "truncated": truncated,
        "machine": cfg["machine"],
        "dtype": cfg["dtype"],
        "stop": stop,
        "vllm_env": vllm_env(),
        "vllm": vllm_version,
    }
    if prompt_version == "training":
        log["prefill"] = prompts.TRAINING_PREFILL
        log["prompt_source"] = prompts.TRAINING_SOURCE
    with open(out_dir / "run_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(log) + "\n")
    print(json.dumps(log))


if __name__ == "__main__":
    main()
