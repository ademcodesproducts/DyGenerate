"""Merging response files from a Modal Volume into HARNESS_SHARED/responses/, and helpers for modal_app.py.

modal_app.py moves the bytes; this module decides which lines to keep, which files to upload and when to stop a
run. It does not import modal, so its tests run anywhere (tests/test_modal_sync.py).
"""

import json
import subprocess
import time
from pathlib import Path

RUN_LOG = "run_log.jsonl"


def complete_lines(data):
    """The complete JSON lines in a file's bytes, and how many lines were dropped.

    Lines are split as bytes before decoding, so a line cut inside a multi-byte character (a Volume committed
    while run_vllm.py was writing) is dropped like any other cut line. A last line without a final newline is
    kept if it parses: then it is complete.
    """
    lines, dropped = [], 0
    for raw in data.split(b"\n"):
        if not raw.strip():
            continue
        try:
            line = raw.decode("utf-8")
            json.loads(line)
        except ValueError:  # UnicodeDecodeError and JSONDecodeError are both ValueErrors
            dropped += 1
            continue
        lines.append(line)
    return lines, dropped


def jsonl_problems(path):
    """Why run_vllm.py could not safely append to this file, as a list of messages (empty: it can)."""
    data = Path(path).read_bytes()
    if not data:
        return []
    problems = []
    for number, raw in enumerate(data.split(b"\n"), 1):
        if not raw.strip():
            continue
        try:
            json.loads(raw.decode("utf-8"))
        except ValueError:
            problems.append(f"line {number} is not valid JSON")
    if not data.endswith(b"\n"):
        problems.append("the file does not end with a newline, so the next record would be glued onto the last")
    return problems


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


# ---------------------------------------------------------------- what the image ships


def tracked_files(root):
    """Paths git tracks under root (posix, relative). Raises if git cannot list them."""
    out = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=True
    ).stdout
    return {p for p in out.decode("utf-8").split("\0") if p}


def untracked_filter(root, tracked):
    """An ignore function for modal's add_local_dir: True for every path that is not tracked by git.

    modal calls it with paths relative to root, for folders (to prune them) and for files.
    """
    root = Path(root)
    tracked = set(tracked)
    folders = {str(Path(p).parent.as_posix()) for p in tracked}
    folders |= {f.rsplit("/", i)[0] for f in list(folders) for i in range(1, f.count("/") + 1)}

    def ignore(rel):
        key = Path(rel).as_posix()
        if (root / rel).is_dir():
            return key not in folders
        return key not in tracked

    return ignore


# ---------------------------------------------------------------- the run in the container


def run_with_commits(cmd, cwd, commit, every_seconds, deadline=None):
    """Run cmd, calling commit() every every_seconds and once at the end. Returns the exit code.

    deadline (time.time() value): past it, the run is killed and the exit code is None. A deadline that has
    already passed starts nothing.
    """
    if deadline is not None and time.time() >= deadline:
        print("Time budget already used up: not starting run_vllm.py.")
        return None
    proc = subprocess.Popen(cmd, cwd=cwd)
    code = None
    while True:
        wait = every_seconds if deadline is None else max(0.0, min(every_seconds, deadline - time.time()))
        try:
            code = proc.wait(timeout=wait)
            break
        except subprocess.TimeoutExpired:
            if deadline is not None and time.time() >= deadline:
                print("Time budget used up: stopping run_vllm.py (rerun the same command to resume).")
                proc.kill()
                proc.wait()
                code = None
                break
            _safe(commit)
    _safe(commit)
    return code


def deadline_for(path, budget_seconds, now=None):
    """The run's deadline, kept in a file so that a restarted attempt (after preemption) keeps the first one.

    Returns (deadline, created): created is True if this call wrote the file.
    """
    path = Path(path)
    now = time.time() if now is None else now
    if path.exists():
        try:
            return float(path.read_text().strip()), False
        except ValueError:
            pass
    deadline = now + budget_seconds
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{deadline}\n")
    return deadline, True


def _safe(commit):
    try:
        commit()
    except Exception as exc:  # a failed commit must not kill the run; the next one retries
        print(f"WARNING: volume commit failed: {exc!r}")
