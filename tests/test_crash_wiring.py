"""run_search with the dashcam crash model: used for dashcam collision searches, a clean fallback otherwise."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import FakePerception
from qwerty.config import CrashModelConfig
from qwerty.orchestrator import SearchRequest, run_search, run_warnings
from test_orchestrator import cfg, collision_script, write_clip


class FakeCrashModel:
    def __init__(self, p=0.95, fail_load=False):
        self.p, self.fail_load, self.loaded, self.windows = p, fail_load, False, 0

    def load(self):
        if self.fail_load:
            raise RuntimeError("CUDA error: no kernel image")
        self.loaded = True

    def score(self, x):
        self.windows += len(x)
        return np.full(len(x), self.p, np.float32)


@pytest.fixture
def clip(tmp_path):
    return write_clip(tmp_path / "clip.mp4", n=150)


def search(tmp_path, clip, prompt="car collision", camera="dashcam", model=None, **kw):
    c = cfg(tmp_path, local_only=True)
    c.fast.camera_mode = camera
    c.crash.enabled = True
    for k, v in kw.items():
        setattr(c.crash, k, v)
    return run_search(SearchRequest(video=str(clip), prompt=prompt), c,
                      perception=FakePerception(collision_script()), crash_model=model)


def test_dashcam_collision_search_uses_the_model_instead_of_the_rule(tmp_path, clip):
    m = FakeCrashModel()
    res = search(tmp_path, clip, model=m)
    assert m.loaded and m.windows > 0
    assert len(res.incidents) == 1
    inc = res.incidents[0]
    assert inc.verdict.mode == "fast_rule" and inc.verdict.anomaly_type == "collision"
    assert "crash model" in inc.detail
    s = res.summary["crash_model"]
    assert s["status"] == "on" and s["alarms"] == 1 and s["windows_scored"] == m.windows


def test_quiet_model_means_no_collision_even_where_the_rule_would_fire(tmp_path, clip):
    res = search(tmp_path, clip, model=FakeCrashModel(p=0.1))
    assert res.incidents == []


def test_without_installed_weights_the_rule_runs_and_the_run_says_so(tmp_path, clip):
    res = search(tmp_path, clip)
    rule = [i for i in res.incidents if i.verdict.mode == "fast_rule"]
    assert len(rule) == 1 and "crash model" not in rule[0].detail
    assert res.summary["crash_model"]["status"] == "not_installed"
    assert any("fetch_crash_model" in w for w in run_warnings(res.summary, res.incidents))


def test_model_that_cannot_load_falls_back_to_the_rule(tmp_path, clip):
    res = search(tmp_path, clip, model=FakeCrashModel(fail_load=True))
    assert len([i for i in res.incidents if i.verdict.mode == "fast_rule"]) == 1
    assert res.summary["crash_model"]["status"].startswith("failed")
    assert any("could not run" in w for w in run_warnings(res.summary, res.incidents))


def test_cctv_and_non_collision_searches_never_use_the_model(tmp_path, clip):
    for camera, prompt in (("cctv", "car collision"), ("dashcam", "person loitering")):
        m = FakeCrashModel()
        res = search(tmp_path, clip, prompt=prompt, camera=camera, model=m)
        assert not m.loaded and m.windows == 0
        assert res.summary["crash_model"]["status"] == "not_requested"
        assert not any("crash model" in w for w in run_warnings(res.summary, res.incidents))


def test_model_is_off_until_it_is_switched_on(tmp_path, clip, monkeypatch):
    monkeypatch.delenv("QWERTY_CRASH_MODEL", raising=False)
    c = cfg(tmp_path, local_only=True)
    c.fast.camera_mode = "dashcam"
    m = FakeCrashModel()
    res = run_search(SearchRequest(video=str(clip), prompt="car collision"), c,
                     perception=FakePerception(collision_script()), crash_model=m)
    assert not m.loaded and m.windows == 0
    assert len([i for i in res.incidents if i.verdict.mode == "fast_rule"]) == 1
    assert not any("crash model" in w for w in run_warnings(res.summary, res.incidents))


@pytest.mark.parametrize("value,on", [("1", True), ("true", True), ("ON", True), ("0", False), ("", False), ("no", False)])
def test_environment_switch(monkeypatch, value, on):
    monkeypatch.setenv("QWERTY_CRASH_MODEL", value)
    assert CrashModelConfig().enabled is on


def test_disabled_in_config_means_the_rule(tmp_path, clip):
    m = FakeCrashModel()
    res = search(tmp_path, clip, model=m, enabled=False)
    assert not m.loaded
    assert res.summary["crash_model"]["status"] == "disabled"
