"""Merging response files from a Modal Volume into HARNESS_SHARED/responses/, and the run loop in the container.

modal_app.py moves the bytes; this module decides which lines to keep. It does not import modal, so its tests
run anywhere (tests/test_modal_sync.py).
"""

import json
import subprocess
from pathlib import Path

RUN_LOG = "run_log.jsonl"


def complete_lines(data):
    """The complete JSON lines in a file's bytes, and how many lines were dropped.

    A Volume committed while run_vllm.py was writing can end in a cut-off line; such lines are dropped.
    """
    parts = data.decode("utf-8").split("\n")
    tail = parts.pop()  # "" when the file ends with a newline, else a line that was cut off
    lines, dropped = [], int(bool(tail.strip()))
    for line in parts:
        if not line.strip():
            continue
        try:
            json.loads(line)
        except ValueError:
            dropped += 1
            continue
        lines.append(line)
    return lines, dropped


def response_key(line):
    rec = json.loads(line)
    return rec["item_id"], rec["prompt_version"], rec["sample"]


def new_lines(local_lines, remote_lines, keyed):
    """Remote lines that the local file does not have yet, in remote order, and the number of conflicts.

    keyed (response files): a remote record is new if its (item_id, prompt_version, sample) is not local yet.
    A remote record whose key is already local with different content is a conflict and is not added, so a
    sample is never counted twice.
    Not keyed (run_log.jsonl): a line is new if the same line is not local yet.
    """
    if not keyed:
        have = set(local_lines)
        out = []
        for line in remote_lines:
            if line not in have:
                out.append(line)
                have.add(line)
        return out, 0
    local = {response_key(line): line for line in local_lines}
    out, conflicts = [], 0
    for line in remote_lines:
        key = response_key(line)
        if key not in local:
            out.append(line)
            local[key] = line
        elif local[key] != line:
            conflicts += 1
    return out, conflicts


def merge_into(local_path, remote_bytes):
    """Append to local_path the lines of remote_bytes it does not have. Returns counts for the report."""
    local_path = Path(local_path)
    keyed = local_path.name != RUN_LOG
    remote, dropped = complete_lines(remote_bytes)
    local_bytes = local_path.read_bytes() if local_path.exists() else b""
    local, _ = complete_lines(local_bytes)
    add, conflicts = new_lines(local, remote, keyed)
    if add:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        with open(local_path, "a", encoding="utf-8", newline="\n") as f:
            if local_bytes and not local_bytes.endswith(b"\n"):
                f.write("\n")
            f.write("".join(line + "\n" for line in add))
    return {"added": len(add), "conflicts": conflicts, "dropped": dropped}


def run_with_commits(cmd, cwd, commit, every_seconds):
    """Run cmd and call commit() every every_seconds while it runs, and once at the end. Returns the exit code."""
    proc = subprocess.Popen(cmd, cwd=cwd)
    while True:
        try:
            code = proc.wait(timeout=every_seconds)
            break
        except subprocess.TimeoutExpired:
            _safe(commit)
    _safe(commit)
    return code


def _safe(commit):
    try:
        commit()
    except Exception as exc:  # a failed commit must not kill the run; the next one retries
        print(f"WARNING: volume commit failed: {exc!r}")
