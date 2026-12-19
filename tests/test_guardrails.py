"""EpisodeTracker: persistence, depth sanity, enter/update/exit and re-entry cooldown."""

import pytest

from qwerty.config import FastPathConfig
from qwerty.guardrails import EpisodeEvent, EpisodeTracker
from qwerty.rules import RuleHit

FPS = 30.0


def hit(ids=(1, 2), rule_type="collision_ttc", depths=(10.0, 10.5), idx=0):
    return RuleHit(idx, rule_type, "collision", tuple(ids), [0, 0, 10, 10], "d", tuple(depths))


def drive(e, start, end, hits_fn, fps=FPS):
    """Step from `start` to `end` (exclusive) seconds; collect events as (kind, t_sec, start_sec)."""
    out = []
    n0, n1 = round(start * fps), round(end * fps)
    for n in range(n0, n1):
        t = n / fps
        for ev in e.step(hits_fn(t), t):
            out.append(ev)
    return out


def test_enter_after_three_frames():
    e = EpisodeTracker(FastPathConfig(), FPS, "dashcam")
    assert e.step([hit()], 0.0) == [] and e.step([hit()], 1 / 30) == []
    evs = e.step([hit()], 2 / 30)
    assert [ev.kind for ev in evs] == ["enter"]
    ev = evs[0]
    assert isinstance(ev, EpisodeEvent) and ev.key == (0, (1, 2)) and ev.start_sec == 0.0
    assert ev.t_sec == pytest.approx(2 / 30) and ev.hit is not None


def test_persistence_tolerates_small_gap():
    e = EpisodeTracker(FastPathConfig(), FPS, "dashcam")
    assert e.step([hit()], 0.0) == []
    assert e.step([], 0.05) == [] and e.step([], 0.08) == []
    assert e.step([hit()], 0.1) == []
    assert [ev.kind for ev in e.step([hit()], 0.13)] == ["enter"]


def test_persistence_resets_after_long_gap():
    e = EpisodeTracker(FastPathConfig(), FPS, "dashcam")
    e.step([hit()], 0.0)
    e.step([hit()], 1 / 30)
    assert e.step([hit()], 0.5) == []  # 0.47 s gap > 0.2 s: count restarts
    e.step([hit()], 0.5 + 1 / 30)
    evs = e.step([hit()], 0.5 + 2 / 30)
    assert [ev.kind for ev in evs] == ["enter"] and evs[0].start_sec == pytest.approx(0.5)


def test_long_condition_is_one_episode():
    e = EpisodeTracker(FastPathConfig(), FPS, "dashcam")
    evs = drive(e, 0, 62, lambda t: [hit()] if t < 60 else [])
    kinds = [ev.kind for ev in evs]
    assert kinds.count("enter") == 1 and kinds.count("exit") == 1 and kinds[-1] == "exit"
    assert kinds.count("update") == 60 * 30 - 3
    assert evs[0].start_sec == 0.0
    last_update = [ev for ev in evs if ev.kind == "update"][-1]
    assert last_update.t_sec == pytest.approx(60 - 1 / 30)
    assert evs[-1].t_sec == pytest.approx(60 - 1 / 30) and evs[-1].start_sec == 0.0  # exit carries the end time


def test_exit_after_hold():
    e = EpisodeTracker(FastPathConfig(), FPS, "dashcam")
    evs = drive(e, 0, 3, lambda t: [hit()] if t < 1.0 else [])
    exit_ev = [ev for ev in evs if ev.kind == "exit"]
    assert len(exit_ev) == 1
    # Short absences (< exit_hold_sec) do not end the episode.
    e2 = EpisodeTracker(FastPathConfig(), FPS, "dashcam")
    evs2 = drive(e2, 0, 2.5, lambda t: [hit()] if (t < 1.0 or 1.5 <= t < 2.0) else [])
    assert [ev.kind for ev in evs2].count("enter") == 1 and not any(ev.kind == "exit" for ev in evs2)


def test_exit_emitted_when_hold_elapses():
    e = EpisodeTracker(FastPathConfig(), FPS, "dashcam")
    for n in range(10):
        e.step([hit()], n / 30)
    last = 9 / 30
    assert e.step([], last + 0.9) == []
    evs = e.step([], last + 1.0)
    assert [ev.kind for ev in evs] == ["exit"]


def test_reentry_respects_cooldown():
    e = EpisodeTracker(FastPathConfig(), FPS, "dashcam")
    evs = drive(e, 0, 10.5, lambda t: [hit()] if t < 9.01 else [])  # last hit at 9.0 s
    exit_ev = [ev for ev in evs if ev.kind == "exit"]
    assert len(exit_ev) == 1 and exit_ev[0].t_sec == pytest.approx(9.0)
    # The exit is decided at 10.0 s; hits from 12.0 s are ignored until 18.0 s.
    evs2 = drive(e, 10.5, 20, lambda t: [hit()] if t >= 12.0 else [])
    enters = [ev for ev in evs2 if ev.kind == "enter"]
    assert len(enters) == 1 and 18.0 <= enters[0].t_sec <= 18.2 and enters[0].start_sec >= 18.0


def test_depth_outlier_rejected():
    cfg = FastPathConfig()
    far = EpisodeTracker(cfg, FPS, "dashcam")
    assert all(far.step([hit(depths=(75.0, 10.0))], n / 30) == [] for n in range(10))

    jumpy = EpisodeTracker(cfg, FPS, "dashcam")
    out = []
    for n in range(10):
        d = 10.0 if n % 2 == 0 else 16.0  # 6 m jumps between frames
        out += jumpy.step([hit(depths=(d, 10.0))], n / 30)
    assert out == []

    cctv = EpisodeTracker(cfg, FPS, "cctv")
    out = []
    for n in range(3):
        out += cctv.step([hit(depths=(75.0, 10.0))], n / 30)
    assert [ev.kind for ev in out] == ["enter"]


def test_depth_sanity_only_for_collisions():
    e = EpisodeTracker(FastPathConfig(), FPS, "dashcam")
    out = []
    for n in range(3):
        out += e.step([hit(ids=(4,), rule_type="zone_entry", depths=(90.0,))], n / 30)
    assert [ev.kind for ev in out] == ["enter"]


def test_cooldown_is_per_track_set():
    e = EpisodeTracker(FastPathConfig(), FPS, "dashcam")
    drive(e, 0, 10.5, lambda t: [hit((1, 2))] if t < 9.0 else [])
    evs = drive(e, 10.5, 11, lambda t: [hit((3, 4))])
    assert [ev.kind for ev in evs][:1] == ["enter"] and evs[0].key == (0, (3, 4))


def test_updates_carry_hit_and_start():
    e = EpisodeTracker(FastPathConfig(), FPS, "dashcam")
    evs = drive(e, 0, 0.5, lambda t: [hit()])
    ups = [ev for ev in evs if ev.kind == "update"]
    assert ups and all(ev.hit is not None and ev.start_sec == 0.0 for ev in ups)


def test_close_all_exits_active():
    e = EpisodeTracker(FastPathConfig(), FPS, "dashcam")
    drive(e, 0, 1, lambda t: [hit((1, 2)), hit((5, 6), idx=1)])
    e.step([hit((7, 8))], 1.0)  # still pending: closing does not report it
    evs = e.close_all(1.2)
    assert sorted(ev.key for ev in evs) == [(0, (1, 2)), (1, (5, 6))]
    assert all(ev.kind == "exit" and ev.t_sec == pytest.approx(29 / 30) for ev in evs)
    assert e.close_all(1.3) == []


def test_idle_keys_are_pruned():
    e = EpisodeTracker(FastPathConfig(), FPS, "dashcam")
    drive(e, 0, 1, lambda t: [hit((1, 2))])
    drive(e, 1, 12, lambda t: [])
    assert e.active_keys() == [] and len(e._states) == 0
