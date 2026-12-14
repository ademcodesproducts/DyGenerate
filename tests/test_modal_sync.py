"""Merging Modal Volume response files into local ones (modal_sync.py; no modal needed)."""

import json
import sys

import modal_sync


def rec(item, sample=0, text="t", prompt="native"):
    return json.dumps({"item_id": item, "prompt_version": prompt, "sample": sample, "text": text})


def blob(*lines, cut=None):
    data = "".join(line + "\n" for line in lines)
    if cut:
        data += cut  # a line cut off mid-write
    return data.encode()


def test_complete_lines_drops_a_cut_off_last_line():
    lines, dropped = modal_sync.complete_lines(blob(rec("a"), rec("b"), cut='{"item_id": "c", "pro'))
    assert lines == [rec("a"), rec("b")] and dropped == 1
    assert modal_sync.complete_lines(b"") == ([], 0)


def test_complete_lines_drops_a_broken_middle_line():
    lines, dropped = modal_sync.complete_lines(blob(rec("a"), '{"item_id": "x"', rec("b")))
    assert lines == [rec("a"), rec("b")] and dropped == 1


def test_merge_into_new_file(tmp_path):
    path = tmp_path / "m" / "f_native.jsonl"
    stats = modal_sync.merge_into(path, blob(rec("a"), rec("b")))
    assert stats == {"added": 2, "conflicts": 0, "dropped": 0}
    assert path.read_bytes() == blob(rec("a"), rec("b"))


def test_merge_appends_only_new_records(tmp_path):
    path = tmp_path / "f_native.jsonl"
    path.write_bytes(blob(rec("a"), rec("b")))
    stats = modal_sync.merge_into(path, blob(rec("a"), rec("b"), rec("c"), cut="{"))
    assert stats == {"added": 1, "conflicts": 0, "dropped": 1}
    assert path.read_bytes() == blob(rec("a"), rec("b"), rec("c"))
    # idempotent: pulling the same remote file again adds nothing
    assert modal_sync.merge_into(path, blob(rec("a"), rec("b"), rec("c")))["added"] == 0
    assert path.read_bytes() == blob(rec("a"), rec("b"), rec("c"))


def test_merge_never_counts_a_sample_twice(tmp_path):
    """A remote record for a (item, prompt, sample) that is already local with other text is a conflict."""
    path = tmp_path / "f_native.jsonl"
    path.write_bytes(blob(rec("a", text="local")))
    stats = modal_sync.merge_into(path, blob(rec("a", text="remote"), rec("a", sample=1)))
    assert stats == {"added": 1, "conflicts": 1, "dropped": 0}
    assert path.read_bytes() == blob(rec("a", text="local"), rec("a", sample=1))


def test_merge_repairs_a_missing_final_newline(tmp_path):
    path = tmp_path / "f_native.jsonl"
    path.write_bytes(rec("a").encode())  # no trailing newline
    modal_sync.merge_into(path, blob(rec("b")))
    assert path.read_bytes() == blob(rec("a"), rec("b"))


def test_run_log_merges_by_whole_line(tmp_path):
    path = tmp_path / "run_log.jsonl"
    old = json.dumps({"time": "1", "items": 5})
    new = json.dumps({"time": "2", "items": 5})
    path.write_bytes(blob(old))
    assert modal_sync.merge_into(path, blob(old, new)) == {"added": 1, "conflicts": 0, "dropped": 0}
    assert path.read_bytes() == blob(old, new)


def test_run_with_commits_commits_during_and_after(tmp_path):
    commits = []
    code = modal_sync.run_with_commits(
        [sys.executable, "-c", "import time; time.sleep(1.2)"], tmp_path, lambda: commits.append(1), 0.3
    )
    assert code == 0
    assert len(commits) >= 3  # at least two while running, one at the end


def test_run_with_commits_survives_a_failing_commit_and_returns_the_exit_code(tmp_path):
    def bad():
        raise RuntimeError("network")

    code = modal_sync.run_with_commits([sys.executable, "-c", "raise SystemExit(3)"], tmp_path, bad, 5)
    assert code == 3
