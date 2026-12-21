"""Crash lane: 2 s windows from the frame loop to the crash model, alarms back as collision candidates."""

import threading
import time

import numpy as np
import pytest

from qwerty.config import CrashModelConfig
from qwerty.crash_lane import CrashLane
from qwerty.video_source import TimedFrame


class FakeModel:
    """Returns the queued probabilities in window order; records what it was given."""

    def __init__(self, probs=None, default=0.0, gate: threading.Event | None = None, fail: bool = False):
        self.probs = list(probs or []); self.default = default; self.gate = gate; self.fail = fail
        self.shapes = []; self.means = []; self.calls = 0

    def score(self, x):
        if self.gate is not None:
            self.gate.wait(5)
        self.calls += 1
        if self.fail:
            raise RuntimeError("CUDA out of memory")
        self.shapes.append(x.shape); self.means.extend(float(w.mean()) for w in x)
        return np.array([self.probs.pop(0) if self.probs else self.default for _ in range(len(x))], np.float32)


def frames(seconds, fps=30.0, value=100, size=(48, 64)):
    for i in range(int(seconds * fps)):
        yield TimedFrame(np.full((*size, 3), value, np.uint8), i / fps, i)


def run(lane, src):
    for tf in src:
        lane.observe(tf)
    return lane.finish(10.0)


def cfg(**kw):
    c = CrashModelConfig(threshold=0.8, stride_sec=0.5, batch=4, queue_size=8, merge_sec=3.0, baseline_sec=0.0)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def test_windows_are_16_frames_at_8_fps_every_stride():
    m = FakeModel()
    lane = CrashLane(cfg(), m, recorded=True); lane.start()
    run(lane, frames(6.0))
    lane.stop()
    # 48 frames at 8 fps; the first full window ends at frame 15, then one every 4 frames: 15, 19, ..., 47
    assert sum(s[0] for s in m.shapes) == 9
    assert all(s[1:] == (16, 3, 256, 256) for s in m.shapes)
    assert lane.stats["windows_scored"] == 9


def _window_end(k):  # end time of the k-th window (frame 15 + 4k at 8 fps, read from a 30 fps source)
    return np.ceil((15 + 4 * k) / 8 * 30) / 30


def test_a_run_above_threshold_is_one_collision_candidate():
    m = FakeModel([0.1, 0.2, 0.85, 0.95, 0.9, 0.3, 0.1, 0.1, 0.1])
    lane = CrashLane(cfg(), m, recorded=True); lane.start()
    cands, updates = run(lane, frames(6.0))
    lane.stop()
    assert len(cands) == 1
    c = cands[0]
    assert c.mode == "fast_rule" and c.anomaly_type == "collision" and c.track_ids == ()
    assert c.t_sec == pytest.approx(_window_end(3), abs=1e-6)  # the peak window
    assert c.end_sec == pytest.approx(_window_end(4), abs=1e-6)  # the last window above the threshold
    assert c.start_sec == pytest.approx(_window_end(2) - 15 / 8, abs=0.05)  # first frame of the first window
    assert "0.95" in c.detail
    assert c.bbox == [0, 0, 64, 48]
    assert len(c.strip) == 3 and c.strip[0].t_sec < c.t_sec <= c.strip[2].t_sec + 1e-9
    assert [u.kind for u in updates] == ["exit"] and updates[0].episode_key == c.episode_key


def test_close_runs_merge_and_far_runs_do_not():
    near = FakeModel([0.9, 0.1, 0.9] + [0.1] * 20)  # 0.5 s apart
    lane = CrashLane(cfg(), near, recorded=True); lane.start()
    assert len(run(lane, frames(10.0))[0]) == 1
    lane.stop()
    far = FakeModel([0.9] + [0.1] * 8 + [0.9] + [0.1] * 20)  # 4.5 s apart
    lane = CrashLane(cfg(), far, recorded=True); lane.start()
    assert len(run(lane, frames(14.0))[0]) == 2
    lane.stop()


def test_alarm_still_open_at_the_end_is_reported():
    m = FakeModel(default=0.9)
    lane = CrashLane(cfg(), m, recorded=True); lane.start()
    cands, _ = run(lane, frames(4.0))
    lane.stop()
    assert len(cands) == 1


def test_candidates_arrive_through_poll_on_the_caller_thread():
    m = FakeModel([0.9] + [0.1] * 30)
    lane = CrashLane(cfg(), m, recorded=True); lane.start()
    got = []
    for tf in frames(8.0):
        lane.observe(tf)
        got += lane.poll()[0]
    deadline = time.time() + 5
    while not got and time.time() < deadline:
        time.sleep(0.05); got += lane.poll()[0]
    lane.stop()
    assert len(got) == 1


def test_model_gets_a_copy_of_each_frame():
    m = FakeModel()
    lane = CrashLane(cfg(), m, recorded=True); lane.start()
    src = list(frames(2.0, value=200))
    for tf in src:
        lane.observe(tf)
        tf.frame[...] = 0  # the caller reuses its buffer
    lane.finish(10.0); lane.stop()
    assert m.means and min(m.means) > 0.5  # 200/255 normalised is well above 0; zeros would be negative


def test_live_source_drops_windows_instead_of_blocking():
    gate = threading.Event()
    m = FakeModel(gate=gate)
    lane = CrashLane(cfg(queue_size=1, batch=1), m, recorded=False); lane.start()
    t0 = time.perf_counter()
    for tf in frames(10.0):
        lane.observe(tf)
    assert time.perf_counter() - t0 < 3.0
    gate.set(); lane.finish(10.0); lane.stop()
    assert lane.stats["windows_dropped"] > 0


def test_recorded_file_waits_for_the_model_instead_of_dropping():
    m = FakeModel()
    slow = m.score

    def score(x):
        time.sleep(0.02)
        return slow(x)

    m.score = score
    lane = CrashLane(cfg(queue_size=1, batch=1), m, recorded=True); lane.start()
    run(lane, frames(10.0))
    lane.stop()
    assert lane.stats["windows_dropped"] == 0 and lane.stats["windows_scored"] == 17


def test_model_failure_is_reported_and_never_raises():
    m = FakeModel(fail=True)
    lane = CrashLane(cfg(), m, recorded=True); lane.start()
    cands, _ = run(lane, frames(6.0))
    lane.stop()
    assert cands == []
    assert "CUDA out of memory" in lane.stats["error"]
    assert m.calls == 1  # the lane stops calling a failed model


def _alarm_times(probs, seconds, **kw):
    lane = CrashLane(cfg(threshold=0.95, **kw), FakeModel(probs), recorded=True); lane.start()
    cands, _ = run(lane, frames(seconds))
    lane.stop()
    return cands


def test_scores_that_are_always_high_do_not_keep_raising_alarms():
    busy = [0.1] + [0.9] * 11 + [0.97] * 8  # busy traffic: a small rise over an already high level
    assert _alarm_times(busy, 12.0, baseline_sec=20.0) == []
    assert len(_alarm_times(busy, 12.0, baseline_sec=0.0)) == 1  # the plain threshold would fire


def test_a_jump_from_a_quiet_drive_still_raises_an_alarm():
    [c] = _alarm_times([0.1] * 12 + [0.97, 0.99, 0.96] + [0.1] * 5, 12.0, baseline_sec=20.0)
    assert c.t_sec == pytest.approx(_window_end(13), abs=1e-6)
    assert "0.99" in c.detail  # the model's own score is reported


def test_the_usual_level_forgets_old_traffic():
    probs = [0.9] * 10 + [0.1] * 12 + [0.98] + [0.1] * 6
    assert len(_alarm_times(probs, 16.5, baseline_sec=5.0)) == 1


def test_a_crash_in_the_first_seconds_is_not_hidden_by_missing_history():
    assert len(_alarm_times([0.97, 0.98, 0.97] + [0.1] * 6, 6.0, baseline_sec=20.0)) == 1


def test_default_settings_compare_with_the_usual_level():
    c = CrashModelConfig()
    assert (c.threshold, c.baseline_sec) == (0.95, 20.0)
