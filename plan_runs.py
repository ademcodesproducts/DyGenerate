"""Plans, launches and tracks Modal runs of modal_app.py from a manifest (default HARNESS_SHARED/runs.toml).

    python plan_runs.py plan   [--budget USD]           cost table and checks; starts nothing
    python plan_runs.py start  --budget USD [RUN ...]   launch approved runs that were never started
    python plan_runs.py status                          one table for all runs (also logs/status.md)
    python plan_runs.py resume --budget USD RUN [...]   relaunch a run with its first command

Rules the launcher enforces:
- It starts only runs with `approved = true` in the manifest. The human approves each paid launch.
- The worst-case cost of one start or resume command must fit in --budget: (cap_hours + 10 min backstop) x price.
- Before any launch it asks Modal which apps are live (`modal app list --json`) and refuses if this run, or any
  run of the same model, is still live: a run that lost its local connection keeps going with --detach, and a
  relaunch on top of it would write the same files twice. At most one live run per model, because runs of a
  model share responses/<model>/run_log.jsonl on the Volume. Any live dygen-* app whose model the launcher cannot
  tell (from the manifest or logs/) blocks too, and an app list it cannot read stops everything.
- No relaunch of a run within RELAUNCH_WAIT_MINUTES of its last launch (Modal may not list the new app yet), or
  while that launch's local process is still running.
- It refuses a dirty tracked tree (the shipped code would not be the recorded commit) unless --allow-dirty.
- It never passes --fresh. It never writes to responses/; it only reads them for progress.

Per run, in HARNESS_SHARED/logs/: <run>.log (console output of every attempt), <run>.<n>.manifest.json (model,
revision, vLLM version, harness commit, hashes of requirements-modal.txt and the item files, batch size, cap,
command), <run>.status.json (attempts, the cost ledger). docs/setup_modal.md has the manifest format.
"""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import config
import items
import run_vllm

MACHINE = "modal_l40s"
DEFAULT_PRICE_PER_HOUR = 2.2  # L40S with CPU and memory, USD (docs/setup_modal.md; check the dashboard)
MIN_PRICE_PER_HOUR = 1.0  # an L40S never costs less (GPU alone ~$1.99/h); a lower price is a typo
BACKSTOP_HOURS = 10 / 60  # modal_app.py sets Modal's own timeout 10 minutes above the time budget
MAX_CAP_HOURS = 24.0
RELAUNCH_WAIT_MINUTES = 5  # a new app may take minutes to appear in `modal app list`; no relaunch before that
APP_PREFIX = "dygen-"
LEGACY_APP = "dygenerate-harness"  # apps started with plain `modal run modal_app.py` (no --name)
NOT_LIVE_STATES = {"stopped", "disabled"}

RUN_KEYS = {"id", "model", "items", "prompts", "batch_size", "cap_hours", "samples", "limit", "approved", "note",
            "responses_subdir"}
REQUIRED_KEYS = {"id", "model", "items", "batch_size", "cap_hours"}
SETTINGS_KEYS = {"price_per_hour"}
ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{0,50}$")


# ---------------------------------------------------------------- the outside world (replaced in tests)


class System:
    """git, Modal, processes and the clock. Tests pass a fake with the same methods."""

    def now(self):
        return datetime.now(UTC).isoformat(timespec="seconds")

    def git_commit(self):
        return self._git("rev-parse", "HEAD").strip()

    def git_dirty(self):
        return bool(self._git("status", "--porcelain", "--untracked-files=no").strip())

    def app_list(self):
        """Modal apps as dicts with app_id, description, state, ... Raises if Modal cannot be asked."""
        out = subprocess.run(
            [sys.executable, "-m", "modal", "app", "list", "--json"],
            capture_output=True, text=True, encoding="utf-8", env=_utf8_env(), check=True,
        ).stdout
        return json.loads(out)

    def launch(self, cmd, log_path):
        """Start cmd in the background, appending its output to log_path. Returns the process id."""
        log = open(log_path, "a", encoding="utf-8")
        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        proc = subprocess.Popen(
            cmd, cwd=config.ROOT, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            env=_utf8_env(), **kwargs,
        )
        log.close()
        return proc.pid

    def pid_alive(self, pid):
        """True if a process with this id is running here (it may be another process that reused the id)."""
        if not pid:
            return False
        if os.name == "nt":
            out = subprocess.run(
                ["tasklist", "/FI", f"PID eq {int(pid)}", "/NH"], capture_output=True, text=True
            ).stdout
            return str(int(pid)) in out.split()
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def _git(self, *args):
        return subprocess.run(
            ["git", "-C", str(config.ROOT), *args], capture_output=True, text=True, check=True
        ).stdout


def _utf8_env():
    return {**os.environ, "PYTHONIOENCODING": "utf-8"}


# ---------------------------------------------------------------- manifest


class ManifestError(SystemExit):
    pass


def positive_number(x):
    """A real, finite number above zero: not a bool, not nan or inf."""
    return isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x) and x > 0


def whole_number(x):
    return isinstance(x, int) and not isinstance(x, bool)


def check_budget(budget):
    if not positive_number(budget):
        raise SystemExit(f"--budget must be a finite number above 0, not {budget!r}; nothing was started")


def load_manifest(path):
    path = Path(path)
    if not path.is_file():
        raise ManifestError(f"no manifest at {path}; see docs/setup_modal.md for the format")
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    unknown = set(data) - {"settings", "run"}
    if unknown:
        raise ManifestError(f"unknown top-level keys in {path.name}: {sorted(unknown)}")
    settings = data.get("settings", {})
    if set(settings) - SETTINGS_KEYS:
        raise ManifestError(f"unknown [settings] keys: {sorted(set(settings) - SETTINGS_KEYS)}")
    price = settings.get("price_per_hour", DEFAULT_PRICE_PER_HOUR)
    if not positive_number(price) or price < MIN_PRICE_PER_HOUR:
        raise ManifestError(
            f"price_per_hour must be a finite number of at least {MIN_PRICE_PER_HOUR}, not {price!r}"
        )
    runs = [check_run(raw) for raw in data.get("run", [])]
    check_manifest(runs)
    return {"price_per_hour": float(price), "runs": runs}


def check_run(raw):
    rid = raw.get("id", "?")
    unknown = set(raw) - RUN_KEYS
    if unknown:  # a typo such as "aproved" must not pass silently
        raise ManifestError(f"run {rid}: unknown keys {sorted(unknown)}")
    missing = REQUIRED_KEYS - set(raw)
    if missing:
        raise ManifestError(f"run {rid}: missing {sorted(missing)}")
    run = {
        "id": raw["id"],
        "model": raw["model"],
        "items": list(raw["items"]),
        "prompts": list(raw.get("prompts", run_vllm.default_prompt_versions())),
        "batch_size": raw["batch_size"],
        "cap_hours": raw["cap_hours"],
        "samples": raw.get("samples", 0),
        "limit": raw.get("limit", 0),
        "approved": raw.get("approved", False),
        "note": raw.get("note", ""),
        "responses_subdir": raw.get("responses_subdir", ""),
    }
    if not isinstance(run["id"], str) or not ID_PATTERN.match(run["id"]):
        raise ManifestError(f"run id {run['id']!r}: use lowercase letters, digits and '-' (at most 51)")
    if run["approved"] is not True and run["approved"] is not False:
        raise ManifestError(f"run {rid}: approved must be true or false, not {run['approved']!r}")
    if not isinstance(run["model"], str) or run["model"] not in config.MODELS:
        raise ManifestError(f"run {rid}: unknown model {run['model']}")
    try:
        run_vllm.model_config(run["model"], MACHINE)
    except ValueError as exc:
        raise ManifestError(f"run {rid}: {exc}") from None
    try:
        run_vllm.check_prompt_versions(run["model"], config.MODELS[run["model"]], run["prompts"])
    except ValueError as exc:
        raise ManifestError(f"run {rid}: {exc}") from None
    subdir = run["responses_subdir"]
    if subdir != "" and subdir not in run_vllm.RESPONSES_SUBDIRS:
        raise ManifestError(f"run {rid}: unknown responses_subdir {subdir!r}; choose from "
                            f"{sorted(run_vllm.RESPONSES_SUBDIRS)}")
    folder = run_vllm.RESPONSES_SUBDIRS[subdir] if subdir else "items"
    if not run["items"]:
        raise ManifestError(f"run {rid}: no item files")
    for f in run["items"]:
        if not isinstance(f, str) or Path(f).parent != Path(folder) or not f.endswith(".jsonl"):
            raise ManifestError(f"run {rid}: {f!r} is not an item file ({folder}/<name>.jsonl)")
        if f.endswith(".summary.jsonl") or not (config.ROOT / f).is_file():
            raise ManifestError(f"run {rid}: {f} is not a file in {folder}/")
    if not whole_number(run["batch_size"]) or run["batch_size"] < 1:
        raise ManifestError(f"run {rid}: batch_size must be a positive integer")
    if not positive_number(run["cap_hours"]) or run["cap_hours"] > MAX_CAP_HOURS:
        raise ManifestError(f"run {rid}: cap_hours must be a number in (0, {MAX_CAP_HOURS}]")
    for key in ("samples", "limit"):
        if not whole_number(run[key]) or run[key] < 0:
            raise ManifestError(f"run {rid}: {key} must be an integer >= 0 (0 = not set)")
    return run


def check_manifest(runs):
    """Ids are unique, and no two runs would write the same response file."""
    seen, outputs = set(), {}
    for run in runs:
        if run["id"] in seen:
            raise ManifestError(f"run id {run['id']} appears twice")
        seen.add(run["id"])
        for name in output_names(run):
            key = (response_folder(run), name)
            if key in outputs:
                raise ManifestError(
                    f"runs {outputs[key]} and {run['id']} would both write responses/{key[0]}/{name}"
                )
            outputs[key] = run["id"]


def response_folder(run):
    """The run's response folder, relative to responses/."""
    return run_vllm.responses_folder(run["model"], run["responses_subdir"])


def output_names(run):
    return [f"{Path(f).stem}_{p}.jsonl" for f in run["items"] for p in run["prompts"]]


def worst_case_usd(run, price):
    return round((run["cap_hours"] + BACKSTOP_HOURS) * price, 2)


def command(run):
    cmd = [
        sys.executable, "-m", "modal", "run", "--detach", "--name", APP_PREFIX + run["id"], "modal_app.py",
        "--model", run["model"],
        "--items", ",".join(run["items"]),
        "--prompts", ",".join(run["prompts"]),
        "--batch-size", str(run["batch_size"]),
        "--timeout-hours", str(run["cap_hours"]),
    ]
    if run["limit"]:
        cmd += ["--limit", str(run["limit"])]
    if run["samples"]:
        cmd += ["--samples", str(run["samples"])]
    if run["responses_subdir"]:
        cmd += ["--responses-subdir", run["responses_subdir"]]
    return cmd


# ---------------------------------------------------------------- progress (reads responses/, never writes)


def expected_records(run):
    """{output file name: records expected} for a complete run."""
    out = {}
    for f in run["items"]:
        n_items = len(items.read_jsonl(config.ROOT / f))
        if run["limit"]:
            n_items = min(n_items, run["limit"])
        size_name = Path(f).stem.rsplit("_", 1)[-1]
        samples = run["samples"] or config.ITEM_COUNTS.get(size_name, {"samples": 1})["samples"]
        for p in run["prompts"]:
            out[f"{Path(f).stem}_{p}.jsonl"] = n_items * samples
    return out


def done_records(run):
    """{output file name: distinct (item, sample) records present}, for the items this run covers."""
    out = {}
    for f in run["items"]:
        ids = [it["id"] for it in items.read_jsonl(config.ROOT / f)]
        if run["limit"]:
            ids = ids[: run["limit"]]
        wanted = set(ids)
        for p in run["prompts"]:
            name = f"{Path(f).stem}_{p}.jsonl"
            path = config.RESPONSES_DIR / response_folder(run) / name
            keys = set()
            if path.is_file():
                for line in path.read_bytes().split(b"\n"):
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    if rec.get("item_id") in wanted:
                        keys.add((rec["item_id"], rec.get("sample")))
            out[name] = len(keys)
    return out


def progress(run):
    exp, done = expected_records(run), done_records(run)
    return sum(min(done[n], exp[n]) for n in exp), sum(exp.values())


# ---------------------------------------------------------------- state files


def logs_dir():
    return config.SHARED_DIR / "logs"


def status_path(run_id):
    return logs_dir() / f"{run_id}.status.json"


def read_status(run_id):
    path = status_path(run_id)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"run_id": run_id, "attempts": []}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path, normalize_newlines=False):
    data = Path(path).read_bytes()
    if normalize_newlines:  # requirements-modal.txt may be CRLF in a Windows checkout
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def vllm_version():
    for line in (config.ROOT / "requirements-modal.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("vllm=="):
            return line.split("==", 1)[1].strip()
    return None


def run_manifest(run, system, cmd, attempt, price):
    cfg = run_vllm.model_config(run["model"], MACHINE)
    return {
        "run_id": run["id"],
        "attempt": attempt,
        "time": system.now(),
        "model": run["model"],
        "hf_id": cfg["hf_id"],
        "revision": cfg.get("revision"),
        "machine": cfg["machine"],
        "dtype": cfg["dtype"],
        "vllm": vllm_version(),
        "harness_commit": system.git_commit(),
        "requirements_modal_sha256": sha256_file(config.ROOT / "requirements-modal.txt", normalize_newlines=True),
        "item_files": {f: sha256_file(config.ROOT / f) for f in run["items"]},
        "prompts": run["prompts"],
        "batch_size": run["batch_size"],
        "cap_hours": run["cap_hours"],
        "samples": run["samples"],
        "limit": run["limit"],
        "price_per_hour": price,
        "worst_case_usd": worst_case_usd(run, price),
        "app_name": APP_PREFIX + run["id"],
        "command": cmd,
        "note": run["note"],
        "responses_subdir": run["responses_subdir"],
    }


# ---------------------------------------------------------------- Modal liveness


def live_apps(system):
    """Live Modal apps as {description: state}. Raises SystemExit if Modal cannot be asked."""
    try:
        apps = system.app_list()
    except Exception as exc:
        raise SystemExit(f"cannot ask Modal which apps are live ({exc!r}); refusing to launch anything") from None
    if not isinstance(apps, list) or not all(
        isinstance(a, dict) and isinstance(a.get("description"), str) and isinstance(a.get("state"), str)
        for a in apps
    ):
        raise SystemExit(
            "`modal app list --json` did not return entries with 'description' and 'state' "
            "(did the Modal client change?); refusing to launch anything"
        )
    return {a["description"]: a["state"] for a in apps if a["state"] not in NOT_LIVE_STATES}


def known_models(manifest_runs):
    """{run id: set of models} from the manifest and from every launch recorded in logs/ (ids renamed or
    removed from the manifest still count)."""
    models = {}
    for r in manifest_runs:
        models.setdefault(r["id"], set()).add(r["model"])
    if logs_dir().is_dir():
        for path in list(logs_dir().glob("*.status.json")) + list(logs_dir().glob("*.manifest.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                continue
            rid = data.get("run_id")
            if not rid:
                continue
            entry = models.setdefault(rid, set())
            if data.get("model"):
                entry.add(data["model"])
    return models


def overlap_problems(run, live, manifest_runs, allow_unlabeled):
    """Why launching run now could overlap a live run. Any live dygen-* app blocks unless the launcher knows it
    is a run of another model."""
    problems = []
    models = known_models(manifest_runs)
    for name, state in sorted(live.items()):
        if not name.startswith(APP_PREFIX):
            continue
        rid = name[len(APP_PREFIX):]
        if rid == run["id"]:
            problems.append(f"{name} is still live on Modal ({state})")
        elif not models.get(rid):
            problems.append(f"{name} is live on Modal and its model is unknown (not in the manifest or logs/)")
        elif run["model"] in models[rid]:
            problems.append(f"{name}, another run of {run['model']}, is live on Modal")
    if LEGACY_APP in live and not allow_unlabeled:
        problems.append(
            f"an app named {LEGACY_APP} (started without the launcher, model unknown) is live; "
            "wait for it or pass --allow-unlabeled if it is another model"
        )
    return problems


# ---------------------------------------------------------------- commands


def cmd_plan(manifest, system, budget=None, out=print):
    if budget is not None:
        check_budget(budget)
    price = manifest["price_per_hour"]
    rows, pending = [], 0.0
    for run in manifest["runs"]:
        st = read_status(run["id"])
        done, total = progress(run)
        cost = worst_case_usd(run, price)
        if run["approved"] and not st["attempts"] and done < total:
            pending += cost
        rows.append((run["id"], run["model"], "yes" if run["approved"] else "no", str(run["batch_size"]),
                     f"{run['cap_hours']:g}", f"${cost:.2f}", str(len(st["attempts"])), f"{done}/{total}"))
    out(_table(("run", "model", "approved", "batch", "cap h", "worst case", "attempts", "records"), rows))
    ledger = ledger_total()
    out(f"Worst case = (cap + {BACKSTOP_HOURS * 60:.0f} min backstop) x ${price}/h.")
    out(f"Approved, never started: ${pending:.2f}. Worst case of all launches so far (ledger): ${ledger:.2f}.")
    if budget is not None and pending > budget:
        raise SystemExit(f"approved runs not yet started cost up to ${pending:.2f}, over the budget ${budget:.2f}")
    return pending


def cmd_start(manifest, system, budget, run_ids=(), allow_dirty=False, allow_unlabeled=False, out=print):
    runs = select(manifest, run_ids)
    if not run_ids:
        runs = [r for r in runs if r["approved"] and not read_status(r["id"])["attempts"]]
    for run in runs:
        if not run["approved"]:
            raise SystemExit(f"run {run['id']} is not approved in the manifest; nothing was started")
        if read_status(run["id"])["attempts"]:
            raise SystemExit(f"run {run['id']} was started before; use `resume` (nothing was started)")
    return _launch(manifest, system, runs, budget, "start", allow_dirty, allow_unlabeled, out)


def cmd_resume(manifest, system, budget, run_ids, allow_dirty=False, allow_unlabeled=False, out=print):
    if not run_ids:
        raise SystemExit("resume needs run ids")
    runs = select(manifest, run_ids)
    for run in runs:
        if not run["approved"]:
            raise SystemExit(f"run {run['id']} is not approved in the manifest; nothing was started")
        st = read_status(run["id"])
        if not st["attempts"]:
            raise SystemExit(f"run {run['id']} was never started; use `start` (nothing was started)")
        first = st["attempts"][0]["command"]
        if first[1:] != command(run)[1:]:  # the python path may differ; everything else must match
            raise SystemExit(
                f"run {run['id']}: its manifest entry changed since the first launch; "
                "give the new settings a new run id (nothing was started)"
            )
    return _launch(manifest, system, runs, budget, "resume", allow_dirty, allow_unlabeled, out)


def _launch(manifest, system, runs, budget, kind, allow_dirty, allow_unlabeled, out):
    check_budget(budget)
    if not runs:
        out("Nothing to launch.")
        return []
    if len({r["model"] for r in runs}) < len(runs):
        raise SystemExit("two runs of the same model in one launch; start them one after the other")
    price = manifest["price_per_hour"]
    todo = []
    for run in runs:
        done, total = progress(run)
        if done >= total:
            out(f"{run['id']}: all {total} records are already there; skipped")
        else:
            todo.append(run)
    for run in todo:
        attempts = read_status(run["id"])["attempts"]
        if attempts:
            last = attempts[-1]
            age = minutes_between(last["time"], system.now())
            if age < RELAUNCH_WAIT_MINUTES:
                raise SystemExit(
                    f"{run['id']}: attempt {last['attempt']} was launched {age:.1f} min ago; Modal may not list it "
                    f"yet. Wait {RELAUNCH_WAIT_MINUTES} min and check `status` (nothing was started)"
                )
            if system.pid_alive(last.get("pid")):
                raise SystemExit(
                    f"{run['id']}: the process of attempt {last['attempt']} (pid {last.get('pid')}) is still running "
                    "here (nothing was started)"
                )
    cost = sum(worst_case_usd(r, price) for r in todo)
    if cost > budget:
        raise SystemExit(f"worst case ${cost:.2f} is over the budget ${budget:.2f}; nothing was started")
    if todo and system.git_dirty() and not allow_dirty:
        raise SystemExit("tracked files have uncommitted changes; commit them or pass --allow-dirty")
    live = live_apps(system) if todo else {}
    for run in todo:
        problems = overlap_problems(run, live, manifest["runs"], allow_unlabeled)
        if problems:
            raise SystemExit(f"{run['id']}: " + "; ".join(problems) + " (nothing was started)")
    launched = []
    logs_dir().mkdir(parents=True, exist_ok=True)
    for run in todo:
        st = read_status(run["id"])
        attempt = len(st["attempts"]) + 1
        cmd = command(run) if kind == "start" else [sys.executable, *st["attempts"][0]["command"][1:]]
        manifest_path = logs_dir() / f"{run['id']}.{attempt}.manifest.json"
        write_json(manifest_path, run_manifest(run, system, cmd, attempt, price))
        log_path = logs_dir() / f"{run['id']}.log"
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"\n===== {kind} attempt {attempt} at {system.now()}: {' '.join(cmd)}\n")
        pid = system.launch(cmd, log_path)
        st["model"] = run["model"]
        st["attempts"].append({
            "attempt": attempt, "kind": kind, "time": system.now(), "pid": pid, "command": cmd,
            "manifest": manifest_path.name, "worst_case_usd": worst_case_usd(run, price),
            "budget_usd": budget, "launch_worst_case_usd": round(cost, 2),
        })
        write_json(status_path(run["id"]), st)
        out(f"{run['id']}: {kind} attempt {attempt} launched (pid {pid}), log {log_path}")
        launched.append(run["id"])
    return launched


def cmd_status(manifest, system, out=print):
    try:
        live, note = live_apps(system), ""
    except SystemExit as exc:
        live, note = None, f"Modal could not be asked: {exc}"
    rows = []
    for run in manifest["runs"]:
        st = read_status(run["id"])
        done, total = progress(run)
        modal_state = "?" if live is None else live.get(APP_PREFIX + run["id"], "-")
        rows.append((run["id"], run["model"], "yes" if run["approved"] else "no", str(len(st["attempts"])),
                     modal_state, f"{done}/{total}", _last_log_line(run["id"])))
    table = _table(("run", "model", "approved", "attempts", "modal", "records", "last log line"), rows)
    out(table)
    if note:
        out(note)
    if live and LEGACY_APP in live:
        out(f"A live app named {LEGACY_APP} was started without the launcher.")
    logs_dir().mkdir(parents=True, exist_ok=True)
    (logs_dir() / "status.md").write_text(f"Status at {system.now()}\n\n{table}\n{note}\n", encoding="utf-8")
    return rows


def minutes_between(earlier, later):
    """Minutes from one ISO time to another; a time that cannot be read counts as just now (fail closed)."""
    try:
        return (datetime.fromisoformat(later) - datetime.fromisoformat(earlier)).total_seconds() / 60
    except (TypeError, ValueError):
        return 0.0


def select(manifest, run_ids):
    by_id = {r["id"]: r for r in manifest["runs"]}
    missing = [i for i in run_ids if i not in by_id]
    if missing:
        raise SystemExit(f"not in the manifest: {missing}")
    return [by_id[i] for i in run_ids] if run_ids else list(manifest["runs"])


def ledger_total():
    total = 0.0
    if logs_dir().is_dir():
        for path in logs_dir().glob("*.status.json"):
            total += sum(a["worst_case_usd"] for a in json.loads(path.read_text(encoding="utf-8"))["attempts"])
    return round(total, 2)


def _last_log_line(run_id):
    path = logs_dir() / f"{run_id}.log"
    if not path.is_file():
        return ""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    return lines[-1][:80] if lines else ""


def _table(header, rows):
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    fmt = lambda r: "| " + " | ".join(str(x).ljust(w) for x, w in zip(r, widths)) + " |"  # noqa: E731
    return "\n".join([fmt(header), "|" + "|".join("-" * (w + 2) for w in widths) + "|", *map(fmt, rows)])


def main(argv=None, system=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["plan", "start", "status", "resume"])
    ap.add_argument("runs", nargs="*", help="run ids (start: default all approved runs never started)")
    ap.add_argument("--manifest", default=None, help="default: HARNESS_SHARED/runs.toml")
    ap.add_argument("--budget", type=float, default=None, help="USD; required for start and resume")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--allow-unlabeled", action="store_true")
    args = ap.parse_args(argv)
    if "HARNESS_SHARED" not in os.environ:
        raise SystemExit("HARNESS_SHARED is not set")
    system = system or System()
    manifest = load_manifest(args.manifest or config.SHARED_DIR / "runs.toml")
    if args.command == "plan":
        cmd_plan(manifest, system, args.budget)
    elif args.command == "status":
        cmd_status(manifest, system)
    else:
        if args.budget is None:
            raise SystemExit(f"{args.command} needs --budget (USD)")
        fn = cmd_start if args.command == "start" else cmd_resume
        fn(manifest, system, args.budget, args.runs, args.allow_dirty, args.allow_unlabeled)


if __name__ == "__main__":
    main()
