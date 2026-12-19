"""Mode A fast path: perception -> rules -> episodes -> candidates with before/during/after strips."""

import numpy as np
import pytest

from conftest import FakePerception
from qwerty.config import SearchConfig
from qwerty.fast_path import Candidate, EpisodeUpdate, FastPath
from qwerty.schemas import DetectionPlan, FastRule
from qwerty.video_source import TimedFrame

W, H, FPS = 640, 480, 30.0


def plan(classes, rules):
    return DetectionPlan(prompt="p", yolo_classes=classes, fast_rules=rules, needs_semantic_scan=False,
                         vlm_rubric="r", event_labels=["evt"], source="keyword_fallback")


def collision_plan():
    return plan(["car"], [FastRule(type="collision_ttc", subject="car", label="collision")])


def car(tid, bbox, **kw):
    return {"id": tid, "class_name": "car", "bbox": [float(v) for v in bbox], **kw}


def collision_script(pre=30, post=60):
    """Idle cars for `pre` frames, then the v1 detector's approach-and-contact pair, then empty frames."""
    frames = [[car(1, [100, 200, 160, 250])] for _ in range(pre)]
    for f in range(10):
        frames.append([
            car(1, [100, 200, 160, 250], pos_3d=(-2.0, 0.0, 20.0), velocity_3d=(1.0, 0.0, 0.0)),
            car(2, [200 - f * 5, 200, 260 - f * 5, 250], pos_3d=(2.0 - f * 0.3, 0.0, 20.0), velocity_3d=(-3.0, 0.0, 0.0)),
        ])
    for f in range(10, 20):
        frames.append([
            car(1, [120, 200, 180, 250], pos_3d=(-0.5, 0.0, 20.0), velocity_3d=(0.2, 0.0, 0.0), acceleration_3d=(-4.0, 0.0, 0.0)),
            car(2, [140, 200, 200, 250], pos_3d=(0.2, 0.0, 20.2), velocity_3d=(-0.3, 0.0, 0.0), acceleration_3d=(5.0, 0.0, 0.0)),
        ])
    frames += [[] for _ in range(post)]
    return frames


def frame(i, size=(H, W)):
    img = np.zeros((*size, 3), np.uint8)
    img[:, :, 0] = i % 256  # frame identity in the blue channel
    return TimedFrame(img, i / FPS, i)


def make(script, pl=None, got=None, eps=None, cfg=None, size=(W, H)):
    got = [] if got is None else got
    eps = [] if eps is None else eps
    fp = FastPath(cfg or SearchConfig(), pl or collision_plan(), {}, FakePerception(script), got.append, eps.append)
    fp.configure(size[0], size[1], FPS)
    return fp, got, eps


def run_frames(fp, n, size=(H, W)):
    out = []
    for i in range(n):
        out.append(fp.step(frame(i, size)))
    return out


def test_candidate_emitted_with_three_frame_strip():
    fp, got, eps = make(collision_script())
    run_frames(fp, n=len(collision_script()))
    assert len(got) == 1 and len(got[0].strip) == 3 and got[0].strip[1].orig_size == (640, 480)
    b, d, a = got[0].strip
    assert b.t_sec < d.t_sec < a.t_sec and a.t_sec - d.t_sec == pytest.approx(0.5, abs=1 / 30)
    assert d.t_sec - b.t_sec == pytest.approx(0.5, abs=1 / 30)
    c = got[0]
    assert isinstance(c, Candidate) and c.mode == "fast_rule" and c.anomaly_type == "collision"
    assert c.track_ids == (1, 2) and c.episode_key == ("fast_rule", 0, (1, 2))
    assert c.t_sec == d.t_sec and c.frame_idx == d.frame_idx and c.start_sec <= c.t_sec
    assert c.bbox and c.detail and c.end_sec is None
    # The strip holds copies of the right frames.
    assert all(int(s.frame[0, 0, 0]) == s.frame_idx % 256 for s in c.strip)


def test_strip_is_downscaled_copy_with_orig_size():
    size = (1080, 1920)
    script = collision_script()
    fp, got, _ = make(script, size=(1920, 1080))
    frames = [frame(i, size) for i in range(len(script))]
    for f in frames:
        fp.step(f)
    s = got[0].strip[1]
    assert max(s.frame.shape[:2]) == 960 and s.orig_size == (1920, 1080)
    assert not np.shares_memory(s.frame, frames[s.frame_idx].frame)


def test_long_event_one_candidate_with_updates():
    dog = {"id": 7, "class_name": "dog", "bbox": [10.0, 10.0, 60.0, 60.0]}
    script = [[dog]] * 300 + [[]] * 60  # 10 s condition, then 2 s empty
    fp, got, eps = make(script, pl=plan(["dog"], [FastRule(type="object_presence", subject="dog")]))
    run_frames(fp, len(script))
    assert len(got) == 1 and got[0].anomaly_type == "evt" and got[0].track_ids == (7,)
    kinds = [e.kind for e in eps]
    assert kinds.count("update") >= 1 and kinds.count("exit") == 1 and kinds[-1] == "exit"
    assert all(isinstance(e, EpisodeUpdate) and e.episode_key == ("fast_rule", 0, (7,)) for e in eps)
    assert eps[-1].t_sec == pytest.approx(299 / 30)


def test_step_never_calls_emit_synchronously_for_unfinished_strip():
    script = collision_script()
    fp, got, eps = make(script)
    enter_frame = None
    for i in range(len(script)):
        fp.step(frame(i))
        if enter_frame is None and eps:
            enter_frame = i  # first update arrives one frame after enter
        if got:
            emitted_at = i
            break
    else:
        pytest.fail("no candidate")
    d = got[0].strip[1]
    assert emitted_at > d.frame_idx and (emitted_at - d.frame_idx) == 15  # 0.5 s at 30 fps
    assert enter_frame is not None and enter_frame < emitted_at  # updates are not held back


def test_flush_emits_pending_and_exits():
    script = collision_script(post=0)
    fp, got, eps = make(script)
    n = len(script)
    run_frames(fp, n)
    assert got == []  # the "after" frame never arrived
    last = frame(n - 1)
    fp.flush(last)
    assert len(got) == 1 and got[0].strip[2].frame_idx == n - 1
    assert eps and eps[-1].kind == "exit"
    fp.flush(last)
    assert len(got) == 1  # idempotent


def test_small_frames_are_copied_not_aliased():
    script = collision_script()
    fp, got, _ = make(script)
    frames = [frame(i) for i in range(len(script))]
    for f in frames:
        fp.step(f)
    for s in got[0].strip:
        assert not np.shares_memory(s.frame, frames[s.frame_idx].frame)
        assert s.orig_size == (640, 480)


def test_no_tracks_no_candidates():
    fp, got, eps = make([[] for _ in range(300)])
    outs = run_frames(fp, 300)
    assert got == [] and eps == [] and all(o == [] for o in outs)
    fp.flush(frame(299))
    assert got == []


def test_step_returns_tracks_for_other_modes():
    fp, _, _ = make(collision_script())
    outs = run_frames(fp, 5)
    assert [t["id"] for t in outs[0]] == [1]


def test_candidate_ids_are_unique():
    a, ga, _ = make(collision_script())
    b, gb, _ = make(collision_script())
    run_frames(a, len(collision_script()))
    run_frames(b, len(collision_script()))
    assert ga[0].candidate_id != gb[0].candidate_id


def test_rules_use_the_configured_depth_range():
    cfg = SearchConfig()
    cfg.base.depth.max_depth = 100.0
    fp, _, _ = make(collision_script(), cfg=cfg)
    assert fp.rules.max_depth_m == 100.0


def test_configure_required():
    fp = FastPath(SearchConfig(), collision_plan(), {}, FakePerception([]), lambda c: None, lambda u: None)
    with pytest.raises(RuntimeError):
        fp.step(frame(0))
