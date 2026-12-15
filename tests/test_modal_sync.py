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


# ---------------------------------------------------------------- review fixes (GEN-3)


def test_cut_inside_a_multibyte_character_is_dropped_not_a_crash():
    def raw(item, text):  # as run_vllm.py writes it: ensure_ascii=False, so "≠" is 3 bytes of UTF-8
        return json.dumps({"item_id": item, "prompt_version": "native", "sample": 0, "text": text},
                          ensure_ascii=False)

    full = raw("a", "x ≠ y").encode("utf-8")
    cut = full[: full.index("≠".encode()) + 1]  # one byte into the 3-byte "≠"
    lines, dropped = modal_sync.complete_lines(blob(raw("b", "≠ ok")) + cut)
    assert lines == [raw("b", "≠ ok")] and dropped == 1


def test_complete_last_line_without_newline_is_kept():
    lines, dropped = modal_sync.complete_lines(rec("a").encode())
    assert lines == [rec("a")] and dropped == 0


def test_no_duplicate_when_local_lacks_the_final_newline(tmp_path):
    path = tmp_path / "f_native.jsonl"
    path.write_bytes(rec("a").encode())  # complete record, no final newline
    stats = modal_sync.merge_into(path, blob(rec("a"), rec("b")))
    assert stats == {"added": 1, "conflicts": 0, "dropped": 0}
    assert path.read_bytes() == blob(rec("a"), rec("b"))


def test_jsonl_problems(tmp_path):
    good = tmp_path / "good.jsonl"
    good.write_bytes(blob(rec("a"), rec("b")))
    assert modal_sync.jsonl_problems(good) == []
    empty = tmp_path / "empty.jsonl"
    empty.write_bytes(b"")
    assert modal_sync.jsonl_problems(empty) == []
    cut = tmp_path / "cut.jsonl"
    cut.write_bytes(blob(rec("a")) + b'{"item_id": "b", "te')
    problems = modal_sync.jsonl_problems(cut)
    assert any("line 2" in p for p in problems) and any("newline" in p for p in problems)
    no_newline = tmp_path / "nonl.jsonl"
    no_newline.write_bytes(rec("a").encode())
    assert modal_sync.jsonl_problems(no_newline) == [
        "the file does not end with a newline, so the next record would be glued onto the last"
    ]
    bad_utf8 = tmp_path / "bad.jsonl"
    bad_utf8.write_bytes(blob(rec("a")) + "≠".encode()[:1] + b"\n")
    assert modal_sync.jsonl_problems(bad_utf8) == ["line 2 is not valid JSON"]


def _git(repo, *args):
    import subprocess

    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_only_tracked_files_are_shipped(tmp_path):
    repo = tmp_path / "repo"
    (repo / "items").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "notes").mkdir()
    for rel in ["config.py", "items/a.jsonl", "tests/test_x.py", "CLAUDE.local.md", "idea.txt",
                "items/new_untracked.jsonl", "notes/private.md"]:
        (repo / rel).write_text("x")
    _git(repo, "init", "-q")
    _git(repo, "add", "config.py", "items/a.jsonl", "tests/test_x.py")
    tracked = modal_sync.tracked_files(repo)
    assert tracked == {"config.py", "items/a.jsonl", "tests/test_x.py"}
    ignore = modal_sync.untracked_filter(repo, tracked)
    from pathlib import Path

    # files, as modal passes them: relative to the folder
    assert not ignore(Path("config.py")) and not ignore(Path("items/a.jsonl"))
    assert ignore(Path("CLAUDE.local.md")) and ignore(Path("idea.txt"))
    assert ignore(Path("items/new_untracked.jsonl"))
    # folders: kept if they hold a tracked file, pruned otherwise
    assert not ignore(Path("items")) and not ignore(Path("tests"))
    assert ignore(Path("notes"))


def test_untracked_filter_keeps_nested_parent_folders(tmp_path):
    from pathlib import Path

    (tmp_path / "a" / "b").mkdir(parents=True)
    ignore = modal_sync.untracked_filter(tmp_path, {"a/b/c.py"})
    assert not ignore(Path("a")) and not ignore(Path("a/b")) and not ignore(Path("a/b/c.py"))


def test_deadline_survives_a_restart(tmp_path):
    path = tmp_path / ".deadlines" / "fc-123"
    first, created = modal_sync.deadline_for(path, 3600, now=1000.0)
    assert (first, created) == (4600.0, True)
    again, created = modal_sync.deadline_for(path, 3600, now=2000.0)  # restarted attempt: same deadline
    assert (again, created) == (4600.0, False)


def test_run_with_commits_kills_at_the_deadline(tmp_path):
    import time

    commits = []
    t0 = time.time()
    code = modal_sync.run_with_commits(
        [sys.executable, "-c", "import time; time.sleep(30)"], tmp_path, lambda: commits.append(1), 5,
        deadline=time.time() + 1.0,
    )
    assert code is None and time.time() - t0 < 10
    assert commits  # responses written so far are still committed


def test_run_with_commits_starts_nothing_past_the_deadline(tmp_path):
    import time

    marker = tmp_path / "started"
    code = modal_sync.run_with_commits(
        [sys.executable, "-c", f"open({str(marker)!r}, 'w')"], tmp_path, lambda: None, 5, deadline=time.time() - 1
    )
    assert code is None and not marker.exists()
