"""plan_runs.py against a fake System: no Modal, no git, no processes are touched."""

import hashlib
import json
import math
from datetime import datetime, timedelta

import pytest

import config
import items
import plan_runs

FUT_SYN = "items/futoshiki_synlogic_eval_smoke.jsonl"
FUT_RG = "items/futoshiki_reasoning_gym_eval_smoke.jsonl"
CD_TZ = "items/countdown_tinyzero_eval_smoke.jsonl"


T0 = datetime.fromisoformat("2026-12-15T00:00:00+00:00")


class FakeSystem:
    def __init__(self, apps=(), dirty=False, app_list_error=None, minutes=0, alive=()):
        self.apps = list(apps)
        self.dirty = dirty
        self.app_list_error = app_list_error
        self.launched = []
        self.app_list_calls = 0
        self.minutes = minutes  # fake clock: minutes after T0
        self.alive = set(alive)  # pids that are "still running"

    def now(self):
        return (T0 + timedelta(minutes=self.minutes)).isoformat()

    def pid_alive(self, pid):
        return pid in self.alive

    def git_commit(self):
        return "abc123"

    def git_dirty(self):
        return self.dirty

    def app_list(self):
        self.app_list_calls += 1
        if self.app_list_error:
            raise self.app_list_error
        return self.apps

    def launch(self, cmd, log_path):
        self.launched.append((cmd, log_path))
        return 4242


@pytest.fixture
def shared(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SHARED_DIR", tmp_path)
    monkeypatch.setattr(config, "RESPONSES_DIR", tmp_path / "responses")
    return tmp_path


def write_manifest(shared, runs, settings=None):
    lines = []
    if settings:
        lines.append("[settings]")
        lines += [f"{k} = {toml_value(v)}" for k, v in settings.items()]
    for run in runs:
        lines.append("[[run]]")
        for k, v in run.items():
            lines.append(f"{k} = {toml_value(v)}")
    path = shared / "runs.toml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def toml_value(v):
    if isinstance(v, float) and math.isnan(v):
        return "nan"
    if isinstance(v, float) and math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return json.dumps(v)


def run_entry(**kw):
    base = {"id": "fut-syn", "model": "synlogic-7b", "items": [FUT_SYN, FUT_RG], "batch_size": 200,
            "cap_hours": 1.0, "limit": 5, "approved": True}
    base.update(kw)
    return base


def load(shared, runs, **settings):
    return plan_runs.load_manifest(write_manifest(shared, runs, settings or None))


# ---------------------------------------------------------------- manifest checks


@pytest.mark.parametrize("change, message", [
    ({"aproved": True}, "unknown keys"),
    ({"approved": "yes"}, "approved must be true or false"),
    ({"id": "Bad_ID"}, "run id"),
    ({"model": "gpt-9"}, "unknown model"),
    ({"model": ["synlogic-7b"]}, "unknown model"),
    ({"items": ["items/nope.jsonl"]}, "not a file in items/"),
    ({"items": ["config.py"]}, "not an item file"),
    ({"cap_hours": 0}, "cap_hours"),
    ({"cap_hours": 25}, "cap_hours"),
    ({"batch_size": 0}, "batch_size"),
    ({"prompts": ["fancy"]}, "unknown prompt version"),
    ({"limit": -1}, "limit"),
])
def test_manifest_rejects_bad_runs(shared, change, message):
    with pytest.raises(SystemExit, match=message):
        load(shared, [run_entry(**change)])


def test_manifest_rejects_missing_required_key(shared):
    entry = run_entry()
    del entry["cap_hours"]
    with pytest.raises(SystemExit, match="missing"):
        load(shared, [entry])


def test_manifest_rejects_duplicate_ids_and_shared_outputs(shared):
    with pytest.raises(SystemExit, match="appears twice"):
        load(shared, [run_entry(), run_entry(items=[CD_TZ], model="qwen2.5-3b")])
    with pytest.raises(SystemExit, match="would both write"):
        load(shared, [run_entry(), run_entry(id="fut-syn-2", items=[FUT_SYN])])
    # same model, other item files: allowed in the manifest (start keeps them from running at once)
    load(shared, [run_entry(items=[FUT_SYN]), run_entry(id="fut-syn-2", items=[FUT_RG])])


def test_manifest_defaults(shared):
    m = load(shared, [run_entry(approved=False)])
    run = m["runs"][0]
    assert run["prompts"] == ["native", "canonical"] and run["samples"] == 0  # "training" is never a default
    assert m["price_per_hour"] == plan_runs.DEFAULT_PRICE_PER_HOUR
    entry = run_entry()
    del entry["approved"]
    assert load(shared, [entry])["runs"][0]["approved"] is False  # not approved unless it says so


# ---------------------------------------------------------------- plan


def test_plan_costs_and_budget(shared):
    m = load(shared, [run_entry(), run_entry(id="cd", model="qwen2.5-3b", items=[CD_TZ], cap_hours=0.5,
                                             approved=False)], price_per_hour=2.0)
    lines = []
    pending = plan_runs.cmd_plan(m, FakeSystem(), out=lines.append)
    assert pending == pytest.approx((1.0 + 10 / 60) * 2.0, abs=0.01)  # only the approved run counts
    assert "$2.33" in lines[0] and "$1.33" in lines[0] and "0/20" in lines[0]  # 2 files x 5 items x 2 prompts
    with pytest.raises(SystemExit, match="over the budget"):
        plan_runs.cmd_plan(m, FakeSystem(), budget=2.0, out=lines.append)


# ---------------------------------------------------------------- start


def test_start_launches_approved_runs_with_full_record(shared):
    m = load(shared, [run_entry(), run_entry(id="cd", model="qwen2.5-3b", items=[CD_TZ], approved=False)])
    sysm = FakeSystem()
    launched = plan_runs.cmd_start(m, sysm, budget=5, out=lambda *_: None)
    assert launched == ["fut-syn"] and len(sysm.launched) == 1  # the unapproved run is left alone
    cmd, log_path = sysm.launched[0]
    joined = " ".join(cmd)
    assert cmd[1:5] == ["-m", "modal", "run", "--detach"]
    assert "--name dygen-fut-syn modal_app.py" in joined
    assert f"--items {FUT_SYN},{FUT_RG}" in joined and "--prompts native,canonical" in joined
    assert "--batch-size 200" in joined and "--timeout-hours 1.0" in joined and "--limit 5" in joined
    assert "--fresh" not in joined
    assert log_path == shared / "logs" / "fut-syn.log"
    assert "start attempt 1" in log_path.read_text(encoding="utf-8")

    rec = json.loads((shared / "logs" / "fut-syn.1.manifest.json").read_text(encoding="utf-8"))
    assert rec["model"] == "synlogic-7b" and rec["hf_id"] == "MiniMaxAI/SynLogic-7B"
    assert rec["machine"] == "modal_l40s" and rec["dtype"] == "bfloat16"
    assert rec["vllm"] == "0.34.0" and rec["harness_commit"] == "abc123"
    assert rec["batch_size"] == 200 and rec["cap_hours"] == 1.0 and rec["command"] == cmd
    for f in (FUT_SYN, FUT_RG):
        assert rec["item_files"][f] == hashlib.sha256((config.ROOT / f).read_bytes()).hexdigest()
    req = (config.ROOT / "requirements-modal.txt").read_bytes().replace(b"\r\n", b"\n")
    assert rec["requirements_modal_sha256"] == hashlib.sha256(req).hexdigest()

    st = json.loads((shared / "logs" / "fut-syn.status.json").read_text(encoding="utf-8"))
    assert [a["attempt"] for a in st["attempts"]] == [1] and st["attempts"][0]["pid"] == 4242
    assert st["attempts"][0]["budget_usd"] == 5  # the approved budget the launch was checked against
    assert plan_runs.ledger_total() == st["attempts"][0]["worst_case_usd"]


def test_start_refuses_an_unapproved_run_by_name(shared):
    m = load(shared, [run_entry(approved=False)])
    sysm = FakeSystem()
    with pytest.raises(SystemExit, match="not approved"):
        plan_runs.cmd_start(m, sysm, budget=100, run_ids=["fut-syn"], out=lambda *_: None)
    assert sysm.launched == [] and sysm.app_list_calls == 0


def test_start_refuses_over_budget(shared):
    m = load(shared, [run_entry(cap_hours=10)])
    sysm = FakeSystem()
    with pytest.raises(SystemExit, match="over the budget"):
        plan_runs.cmd_start(m, sysm, budget=5, out=lambda *_: None)
    assert sysm.launched == []


def test_start_refuses_when_modal_cannot_be_asked(shared):
    m = load(shared, [run_entry()])
    sysm = FakeSystem(app_list_error=RuntimeError("no network"))
    with pytest.raises(SystemExit, match="cannot ask Modal"):
        plan_runs.cmd_start(m, sysm, budget=5, out=lambda *_: None)
    assert sysm.launched == []


@pytest.mark.parametrize("apps, message", [
    ([{"description": "dygen-fut-syn", "state": "ephemeral (detached)"}], "still live"),
    ([{"description": "dygen-other-syn", "state": "ephemeral"}], "another run of synlogic-7b"),
    ([{"description": "dygenerate-harness", "state": "ephemeral (detached)"}], "without the launcher"),
])
def test_start_refuses_overlap_with_live_apps(shared, apps, message):
    m = load(shared, [run_entry(items=[FUT_SYN]), run_entry(id="other-syn", items=[FUT_RG], approved=False)])
    sysm = FakeSystem(apps=apps)
    with pytest.raises(SystemExit, match=message):
        plan_runs.cmd_start(m, sysm, budget=5, run_ids=["fut-syn"], out=lambda *_: None)
    assert sysm.launched == []


def test_stopped_apps_and_other_models_do_not_block(shared):
    m = load(shared, [run_entry(), run_entry(id="cd", model="qwen2.5-3b", items=[CD_TZ], approved=False)])
    apps = [{"description": "dygen-fut-syn", "state": "stopped"},
            {"description": "dygen-cd", "state": "ephemeral (detached)"}]  # a run of another model
    sysm = FakeSystem(apps=apps)
    assert plan_runs.cmd_start(m, sysm, budget=5, out=lambda *_: None) == ["fut-syn"]


def test_allow_unlabeled_lets_a_legacy_app_pass(shared):
    m = load(shared, [run_entry()])
    sysm = FakeSystem(apps=[{"description": "dygenerate-harness", "state": "ephemeral (detached)"}])
    assert plan_runs.cmd_start(m, sysm, budget=5, allow_unlabeled=True, out=lambda *_: None) == ["fut-syn"]


def test_start_refuses_a_dirty_tree(shared):
    m = load(shared, [run_entry()])
    with pytest.raises(SystemExit, match="uncommitted"):
        plan_runs.cmd_start(m, FakeSystem(dirty=True), budget=5, out=lambda *_: None)
    assert plan_runs.cmd_start(m, FakeSystem(dirty=True), budget=5, allow_dirty=True,
                               out=lambda *_: None) == ["fut-syn"]


def test_start_refuses_two_runs_of_one_model_at_once(shared):
    m = load(shared, [run_entry(items=[FUT_SYN]), run_entry(id="fut-syn-2", items=[FUT_RG])])
    sysm = FakeSystem()
    with pytest.raises(SystemExit, match="same model"):
        plan_runs.cmd_start(m, sysm, budget=10, out=lambda *_: None)
    assert sysm.launched == []


def test_start_twice_needs_resume(shared):
    m = load(shared, [run_entry()])
    plan_runs.cmd_start(m, FakeSystem(), budget=5, out=lambda *_: None)
    assert plan_runs.cmd_start(m, FakeSystem(), budget=5, out=lambda *_: None) == []  # nothing new to start
    with pytest.raises(SystemExit, match="use `resume`"):
        plan_runs.cmd_start(m, FakeSystem(), budget=5, run_ids=["fut-syn"], out=lambda *_: None)


# ---------------------------------------------------------------- progress and resume


def write_responses(shared, model, name, item_ids, samples=1, cut=False):
    path = shared / "responses" / model / name
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"item_id": i, "sample": k}) for i in item_ids for k in range(samples)]
    data = "".join(line + "\n" for line in lines) + ('{"item_id": "x' if cut else "")
    path.write_text(data, encoding="utf-8")


def first_ids(path, n=5):
    return [it["id"] for it in items.read_jsonl(config.ROOT / path)][:n]


def test_progress_counts_distinct_records_and_ignores_cut_lines(shared):
    m = load(shared, [run_entry()])
    run = m["runs"][0]
    write_responses(shared, "synlogic-7b", "futoshiki_synlogic_eval_smoke_native.jsonl", first_ids(FUT_SYN)[:3],
                    cut=True)
    assert plan_runs.progress(run) == (3, 20)


def test_complete_runs_are_skipped(shared):
    m = load(shared, [run_entry()])
    for f in (FUT_SYN, FUT_RG):
        for p in ("native", "canonical"):
            stem = f.split("/")[1].removesuffix(".jsonl")
            write_responses(shared, "synlogic-7b", f"{stem}_{p}.jsonl", first_ids(f))
    sysm = FakeSystem()
    assert plan_runs.cmd_start(m, sysm, budget=5, out=lambda *_: None) == []
    assert sysm.launched == []


def test_resume_reruns_the_first_command(shared):
    m = load(shared, [run_entry()])
    sysm = FakeSystem()
    plan_runs.cmd_start(m, sysm, budget=5, out=lambda *_: None)
    sysm.minutes = plan_runs.RELAUNCH_WAIT_MINUTES + 1
    plan_runs.cmd_resume(m, sysm, budget=5, run_ids=["fut-syn"], out=lambda *_: None)
    (first, _), (second, _) = sysm.launched
    assert second == first
    st = json.loads((shared / "logs" / "fut-syn.status.json").read_text(encoding="utf-8"))
    assert [(a["attempt"], a["kind"]) for a in st["attempts"]] == [(1, "start"), (2, "resume")]
    assert (shared / "logs" / "fut-syn.2.manifest.json").is_file()
    assert plan_runs.ledger_total() == pytest.approx(2 * st["attempts"][0]["worst_case_usd"])


def test_resume_refusals(shared):
    m = load(shared, [run_entry()])
    with pytest.raises(SystemExit, match="never started"):
        plan_runs.cmd_resume(m, FakeSystem(), budget=5, run_ids=["fut-syn"], out=lambda *_: None)
    plan_runs.cmd_start(m, FakeSystem(), budget=5, out=lambda *_: None)
    live = FakeSystem(apps=[{"description": "dygen-fut-syn", "state": "ephemeral (detached)"}], minutes=10)
    with pytest.raises(SystemExit, match="still live"):  # a dropped connection: the run is still going
        plan_runs.cmd_resume(m, live, budget=5, run_ids=["fut-syn"], out=lambda *_: None)
    assert live.launched == []
    changed = load(shared, [run_entry(batch_size=64)])
    with pytest.raises(SystemExit, match="changed since the first launch"):
        plan_runs.cmd_resume(changed, FakeSystem(minutes=10), budget=5, run_ids=["fut-syn"], out=lambda *_: None)
    unapproved = load(shared, [run_entry(approved=False)])
    with pytest.raises(SystemExit, match="not approved"):
        plan_runs.cmd_resume(unapproved, FakeSystem(minutes=10), budget=5, run_ids=["fut-syn"],
                             out=lambda *_: None)


# ---------------------------------------------------------------- status and main


def test_status_table_and_file(shared):
    m = load(shared, [run_entry()])
    plan_runs.cmd_start(m, FakeSystem(), budget=5, out=lambda *_: None)
    sysm = FakeSystem(apps=[{"description": "dygen-fut-syn", "state": "ephemeral (detached)"}])
    rows = plan_runs.cmd_status(m, sysm, out=lambda *_: None)
    assert rows[0][:6] == ("fut-syn", "synlogic-7b", "yes", "1", "ephemeral (detached)", "0/20")
    assert "fut-syn" in (shared / "logs" / "status.md").read_text(encoding="utf-8")
    rows = plan_runs.cmd_status(m, FakeSystem(app_list_error=RuntimeError("offline")), out=lambda *_: None)
    assert rows[0][4] == "?"


def test_launcher_never_writes_responses(shared):
    m = load(shared, [run_entry()])
    write_responses(shared, "synlogic-7b", "futoshiki_synlogic_eval_smoke_native.jsonl", first_ids(FUT_SYN)[:2])
    before = {p: p.read_bytes() for p in (shared / "responses").rglob("*") if p.is_file()}
    sysm = FakeSystem()
    plan_runs.cmd_plan(m, sysm, out=lambda *_: None)
    plan_runs.cmd_start(m, sysm, budget=5, out=lambda *_: None)
    plan_runs.cmd_status(m, sysm, out=lambda *_: None)
    after = {p: p.read_bytes() for p in (shared / "responses").rglob("*") if p.is_file()}
    assert after == before


def test_main_needs_budget_and_shared(shared, monkeypatch):
    write_manifest(shared, [run_entry()])
    monkeypatch.setenv("HARNESS_SHARED", str(shared))
    with pytest.raises(SystemExit, match="needs --budget"):
        plan_runs.main(["start"], system=FakeSystem())
    monkeypatch.delenv("HARNESS_SHARED")
    with pytest.raises(SystemExit, match="HARNESS_SHARED"):
        plan_runs.main(["plan"], system=FakeSystem())


# ---------------------------------------------------------------- review GEN-5 fixes


@pytest.mark.parametrize("budget", [float("nan"), float("inf"), 0, -1, True])
def test_bad_budgets_are_refused(shared, budget):
    m = load(shared, [run_entry()])
    sysm = FakeSystem()
    with pytest.raises(SystemExit, match="--budget must be"):
        plan_runs.cmd_start(m, sysm, budget=budget, out=lambda *_: None)
    with pytest.raises(SystemExit, match="--budget must be"):
        plan_runs.cmd_plan(m, sysm, budget=budget, out=lambda *_: None)
    assert sysm.launched == []


@pytest.mark.parametrize("price", [float("nan"), float("inf"), 0, -2.0, True, 1e-9, 0.5])
def test_bad_prices_are_refused(shared, price):
    with pytest.raises(SystemExit, match="price_per_hour"):
        load(shared, [run_entry()], price_per_hour=price)


@pytest.mark.parametrize("cap", [float("nan"), float("inf"), True])
def test_bad_caps_are_refused(shared, cap):
    with pytest.raises(SystemExit, match="cap_hours"):
        load(shared, [run_entry(cap_hours=cap)])


@pytest.mark.parametrize("field", ["batch_size", "limit", "samples"])
def test_booleans_are_not_numbers(shared, field):
    with pytest.raises(SystemExit, match=field):
        load(shared, [run_entry(**{field: True})])


@pytest.mark.parametrize("path", ["items/README.md", "items/futoshiki_synlogic_eval_smoke.summary.json",
                                  "items/futoshiki_synlogic_eval_smoke.summary.jsonl"])
def test_non_item_files_get_a_clear_error(shared, path):
    with pytest.raises(SystemExit, match="item file|not a file in items"):
        load(shared, [run_entry(items=[path])])


@pytest.mark.parametrize("apps", [
    [{"Description": "dygen-fut-syn", "State": "ephemeral"}],  # keys renamed
    [{"description": "dygen-fut-syn"}],  # no state
    [{"app_id": "ap-1"}],
    {"description": "x", "state": "y"},  # not a list
])
def test_live_check_fails_closed_on_an_unexpected_app_list(shared, apps):
    m = load(shared, [run_entry()])
    sysm = FakeSystem(apps=apps)
    with pytest.raises(SystemExit, match="description' and 'state'"):
        plan_runs.cmd_start(m, sysm, budget=5, out=lambda *_: None)
    assert sysm.launched == []


def test_unknown_live_dygen_app_blocks(shared):
    m = load(shared, [run_entry()])
    sysm = FakeSystem(apps=[{"description": "dygen-mystery", "state": "ephemeral (detached)"}])
    with pytest.raises(SystemExit, match="model is unknown"):
        plan_runs.cmd_start(m, sysm, budget=5, out=lambda *_: None)
    assert sysm.launched == []


def test_a_renamed_run_still_blocks_its_model(shared):
    """fut-syn was launched, then renamed to fut-syn-v2 in the manifest; its live app must still block."""
    plan_runs.cmd_start(load(shared, [run_entry()]), FakeSystem(), budget=5, out=lambda *_: None)
    renamed = load(shared, [run_entry(id="fut-syn-v2")])
    sysm = FakeSystem(apps=[{"description": "dygen-fut-syn", "state": "ephemeral (detached)"}], minutes=10)
    with pytest.raises(SystemExit, match="another run of synlogic-7b"):
        plan_runs.cmd_start(renamed, sysm, budget=5, out=lambda *_: None)
    assert sysm.launched == []


def test_a_run_known_from_logs_as_another_model_does_not_block(shared):
    plan_runs.cmd_start(load(shared, [run_entry(id="cd", model="qwen2.5-3b", items=[CD_TZ])]), FakeSystem(),
                        budget=5, out=lambda *_: None)
    m = load(shared, [run_entry()])  # "cd" is no longer in the manifest, but logs/ say it is qwen2.5-3b
    sysm = FakeSystem(apps=[{"description": "dygen-cd", "state": "ephemeral (detached)"}])
    assert plan_runs.cmd_start(m, sysm, budget=5, out=lambda *_: None) == ["fut-syn"]


def test_resume_waits_after_a_launch(shared):
    m = load(shared, [run_entry()])
    sysm = FakeSystem()
    plan_runs.cmd_start(m, sysm, budget=5, out=lambda *_: None)
    sysm.minutes = plan_runs.RELAUNCH_WAIT_MINUTES - 1
    with pytest.raises(SystemExit, match="min ago"):  # Modal may not list the new app yet
        plan_runs.cmd_resume(m, sysm, budget=5, run_ids=["fut-syn"], out=lambda *_: None)
    assert len(sysm.launched) == 1


def test_resume_refuses_while_the_last_process_runs(shared):
    m = load(shared, [run_entry()])
    sysm = FakeSystem()
    plan_runs.cmd_start(m, sysm, budget=5, out=lambda *_: None)
    sysm.minutes, sysm.alive = 60, {4242}
    with pytest.raises(SystemExit, match="still running here"):
        plan_runs.cmd_resume(m, sysm, budget=5, run_ids=["fut-syn"], out=lambda *_: None)
    sysm.alive = set()
    plan_runs.cmd_resume(m, sysm, budget=5, run_ids=["fut-syn"], out=lambda *_: None)
    assert len(sysm.launched) == 2


def test_status_records_the_model(shared):
    plan_runs.cmd_start(load(shared, [run_entry()]), FakeSystem(), budget=5, out=lambda *_: None)
    st = json.loads((shared / "logs" / "fut-syn.status.json").read_text(encoding="utf-8"))
    assert st["model"] == "synlogic-7b"


# ---------------------------------------------------------------- GEN-7: the "training" prompt version


def test_training_prompt_only_for_flagged_models(shared):
    m = load(shared, [run_entry(id="cd-train", model="countdown-rl-3b-4k", items=[CD_TZ], prompts=["training"])])
    assert m["runs"][0]["prompts"] == ["training"]
    with pytest.raises(SystemExit, match="training_prompt"):
        load(shared, [run_entry(id="cd-train", model="qwen2.5-3b-instruct-4k", items=[CD_TZ],
                                prompts=["training"])])


def test_synlogic_prompt_only_for_futoshiki_models(shared):
    m = load(shared, [run_entry(id="r2-syn", model="synlogic-7b-16k", items=[FUT_SYN, FUT_RG], prompts=["synlogic"])])
    assert m["runs"][0]["prompts"] == ["synlogic"]
    with pytest.raises(SystemExit, match="only for futoshiki"):
        load(shared, [run_entry(id="cd-syn", model="countdown-rl-3b", items=[CD_TZ], prompts=["synlogic"])])


# ---------------------------------------------------------------- GEN-8 R1: the responses sub-folder

REPRO = "repro/synlogic_easy_val.jsonl"


def test_repro_runs_need_the_subfolder(shared):
    m = load(shared, [run_entry(id="r1-syn", model="synlogic-7b-16k", items=[REPRO], prompts=["native"], samples=4, limit=0,
                                responses_subdir="repro_synlogic")])
    run = m["runs"][0]
    cmd = plan_runs.command(run)
    assert cmd[-2:] == ["--responses-subdir", "repro_synlogic"] and f"--items {REPRO}" in " ".join(cmd)
    assert plan_runs.response_folder(run) == "repro_synlogic/synlogic-7b-16k"
    assert plan_runs.progress(run) == (0, 1080)  # 270 items x 4 samples
    with pytest.raises(SystemExit, match="not an item file"):
        load(shared, [run_entry(id="r1-syn", model="synlogic-7b-16k", items=[REPRO], prompts=["native"])])
    with pytest.raises(SystemExit, match="not an item file"):
        load(shared, [run_entry(id="r1-syn", model="synlogic-7b-16k", items=[FUT_SYN], prompts=["native"],
                                responses_subdir="repro_synlogic")])
    with pytest.raises(SystemExit, match="unknown responses_subdir"):
        load(shared, [run_entry(id="r1-syn", model="synlogic-7b-16k", items=[REPRO], responses_subdir="x")])


def test_repro_progress_reads_the_subfolder(shared):
    m = load(shared, [run_entry(id="r1-syn", model="synlogic-7b-16k", items=[REPRO], prompts=["native"], samples=4, limit=0,
                                responses_subdir="repro_synlogic")])
    ids = [it["id"] for it in items.read_jsonl(config.ROOT / REPRO)][:3]
    write_responses(shared, "repro_synlogic/synlogic-7b-16k", "synlogic_easy_val_native.jsonl", ids, samples=4)
    assert plan_runs.progress(m["runs"][0]) == (12, 1080)
