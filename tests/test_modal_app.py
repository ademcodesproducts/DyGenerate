"""modal_app.py's module-level setup, imported against a stub `modal` (no Modal client, no network)."""

import importlib
import sys
import types

import pytest


class _Recorder:
    def __init__(self):
        self.image_env = {}
        self.image_steps = []
        self.function_kwargs = None


def _stub_modal(rec):
    modal = types.ModuleType("modal")

    class Image:
        @classmethod
        def debian_slim(cls, **kw):
            rec.image_steps.append(("debian_slim", kw))
            return cls()

        def apt_install(self, *packages, **kw):
            rec.image_steps.append(("apt_install", packages))
            return self

        def uv_pip_install(self, *packages, **kw):
            rec.image_steps.append(("uv_pip_install", kw))
            return self

        def env(self, variables):
            rec.image_env.update(variables)
            return self

        def add_local_dir(self, *args, **kw):
            rec.image_steps.append(("add_local_dir", args))
            return self

    class App:
        def __init__(self, name):
            self.name = name

        def function(self, **kw):
            rec.function_kwargs = kw
            return lambda f: f

        def local_entrypoint(self, **kw):
            return lambda f: f

    class Volume:
        @staticmethod
        def from_name(name, **kw):
            return types.SimpleNamespace(name=name)

    modal.Image, modal.App, modal.Volume = Image, App, Volume
    modal.is_local = lambda: False  # as in the container: no git call at import
    modal.current_function_call_id = lambda: None
    modal.exception = types.SimpleNamespace(NotFoundError=LookupError)
    modal.volume = types.SimpleNamespace(FileEntryType=types.SimpleNamespace(FILE=1))
    return modal


@pytest.fixture
def modal_app(monkeypatch):
    rec = _Recorder()
    monkeypatch.setitem(sys.modules, "modal", _stub_modal(rec))
    sys.modules.pop("modal_app", None)
    try:
        yield importlib.import_module("modal_app"), rec
    finally:
        sys.modules.pop("modal_app", None)


def test_vllm_env_reaches_the_image_env(modal_app):
    mod, rec = modal_app
    assert mod.VLLM_ENV == {"VLLM_USE_FLASHINFER_SAMPLER": "0"}
    for key, value in mod.VLLM_ENV.items():
        assert rec.image_env[key] == value
    # the harness settings are still there too
    assert rec.image_env["HARNESS_SHARED"] == mod.REMOTE_SHARED
    assert rec.image_env["PYTHONPATH"] == mod.REMOTE_ROOT


def test_image_and_function_settings(modal_app):
    mod, rec = modal_app
    assert ("debian_slim", {"python_version": "3.11"}) in rec.image_steps
    assert ("apt_install", ("build-essential",)) in rec.image_steps
    assert rec.function_kwargs["gpu"] == "L40S"
    assert rec.function_kwargs["retries"] == 0
    assert mod.TRACKED == set()  # not local: git is not called


def test_main_refuses_training_for_an_unflagged_model_before_any_gpu(modal_app, monkeypatch, tmp_path):
    mod, _ = modal_app
    monkeypatch.setenv("HARNESS_SHARED", str(tmp_path))
    with pytest.raises(SystemExit, match="training_prompt"):
        mod.main(model="countdown-rl-3b", items="items/countdown_tinyzero_eval_pilot.jsonl",
                 prompts="native,training")
    with pytest.raises(SystemExit, match="unknown prompt version"):
        mod.main(model="countdown-rl-3b-4k", items="items/countdown_tinyzero_eval_pilot.jsonl", prompts="fancy")


def test_main_refuses_synlogic_for_countdown_before_any_gpu(modal_app, monkeypatch, tmp_path):
    mod, _ = modal_app
    monkeypatch.setenv("HARNESS_SHARED", str(tmp_path))
    with pytest.raises(SystemExit, match="only for futoshiki"):
        mod.main(model="countdown-rl-3b", items="items/countdown_tinyzero_eval_pilot.jsonl", prompts="synlogic")


def test_repro_files_ship_from_repro_and_need_the_subfolder(modal_app, monkeypatch, tmp_path):
    mod, _ = modal_app
    monkeypatch.setenv("HARNESS_SHARED", str(tmp_path))
    repro = "repro/synlogic_easy_val.jsonl"
    tracked = {repro, "items/futoshiki_synlogic_eval_pilot.jsonl"}
    assert [p.name for p in mod.item_paths(repro, tracked=tracked, folder="repro")] == ["synlogic_easy_val.jsonl"]
    with pytest.raises(SystemExit, match="not an item file"):
        mod.item_paths(repro, tracked=tracked)  # default folder: items/
    monkeypatch.setattr(mod, "TRACKED", tracked)
    with pytest.raises(SystemExit, match="unknown --responses-subdir"):
        mod.main(model="synlogic-7b-16k", items=repro, prompts="native", responses_subdir="elsewhere")
    with pytest.raises(SystemExit, match="not an item file"):  # an items/ file cannot go to the repro folder
        mod.main(model="synlogic-7b-16k", items="items/futoshiki_synlogic_eval_pilot.jsonl", prompts="native",
                 responses_subdir="repro_synlogic")
    with pytest.raises(SystemExit, match="not an item file"):  # a repro/ file needs the sub-folder
        mod.main(model="synlogic-7b-16k", items=repro, prompts="native")
