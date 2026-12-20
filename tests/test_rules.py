"""Fast rules, one test per row of the rule table, driven by scripted track snapshots."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from conftest import FakePerception
from qwerty.rules import RuleEngine, RuleHit, normalized_speed
from qwerty.schemas import DetectionPlan, FastRule
from qwerty.video_source import TimedFrame

W, H = 1280, 720


def plan(classes, rules):
    return DetectionPlan(prompt="p", yolo_classes=classes, fast_rules=rules, needs_semantic_scan=False,
                         vlm_rubric="r", event_labels=["evt"], source="keyword_fallback")


def obj(tid, cls, bbox, **kw):
    return {"id": tid, "class_name": cls, "bbox": [float(v) for v in bbox], **kw}


def person(tid, bbox, **kw):
    return obj(tid, "person", bbox, **kw)


def run(eng, frames, fps=30.0):
    fp = FakePerception(frames)
    out = []
    for i in range(len(frames)):
        t = i / fps
        out.append(eng.evaluate(fp.step(TimedFrame(None, t, i)), t, i))
    return out


def first_hit(hits, fps=30.0):
    for i, h in enumerate(hits):
        if h:
            return i / fps
    return None


def engine(classes, rules, zones=None, fps=30.0, mode="dashcam", **kw):
    return RuleEngine(plan(classes, rules), zones or {}, fps, (W, H), mode, **kw)


# ---------------------------------------------------------------- missing_attribute

def test_missing_attribute_fires_after_duration():
    eng = engine(["person", "helmet"], [FastRule(type="missing_attribute", subject="person", other="helmet")])
    hits = run(eng, [[person(1, [100, 100, 160, 300])]] * 46)  # h = 200
    assert hits[44] == [] and hits[45][0].track_ids == (1,)
    h = hits[45][0]
    assert isinstance(h, RuleHit) and h.rule_type == "missing_attribute" and h.rule_index == 0
    assert h.label == "evt" and h.bbox == [100.0, 100.0, 160.0, 300.0]


def test_helmet_flicker_does_not_fire():
    eng = engine(["person", "helmet"], [FastRule(type="missing_attribute", subject="person", other="helmet")])
    helmet = obj(2, "helmet", [120, 100, 140, 120])
    frames = [[person(1, [100, 100, 160, 300])] + ([helmet] if (i // 2) % 2 == 0 else []) for i in range(90)]
    assert all(h == [] for h in run(eng, frames))


def test_missing_attribute_ignores_small_people():
    eng = engine(["person", "helmet"], [FastRule(type="missing_attribute", subject="person", other="helmet")])
    assert all(h == [] for h in run(eng, [[person(1, [100, 100, 130, 190])]] * 90))  # h = 90


def test_missing_attribute_head_region_cctv():
    rule = FastRule(type="missing_attribute", subject="person", other="helmet")
    low_helmet = obj(2, "helmet", [120, 170, 140, 190])  # centre at 40% of the person's height
    frames = [[person(1, [100, 100, 160, 300]), low_helmet]] * 60
    assert first_hit(run(engine(["person", "helmet"], [rule], mode="dashcam"), frames)) is not None
    assert first_hit(run(engine(["person", "helmet"], [rule], mode="cctv"), frames)) is None


# ---------------------------------------------------------------- zones and ghosts

ZONES = {"dock": [(0.0, 0.5), (0.5, 0.5), (0.5, 1.0), (0.0, 1.0)]}


def test_rules_ignore_ghosts():
    eng = engine(["person"], [FastRule(type="zone_entry", subject="person", zone="dock")], ZONES)
    hits = run(eng, [[person(1, [100, 500, 160, 700], time_since_update=2)]] * 10)
    assert all(h == [] for h in hits)


def test_zone_entry_uses_foot_point():
    eng = engine(["person"], [FastRule(type="zone_entry", subject="person", zone="dock")], ZONES)
    # Centre above the zone (y 0.43), feet inside (y 0.56).
    assert run(eng, [[person(1, [100, 220, 160, 400])]])[0][0].track_ids == (1,)
    eng2 = engine(["person"], [FastRule(type="zone_entry", subject="person", zone="dock")], ZONES)
    # Feet right of the zone (x 0.57).
    assert run(eng2, [[person(1, [700, 400, 760, 600])]])[0] == []


def test_zone_unknown_raises():
    with pytest.raises(ValueError):
        engine(["person"], [FastRule(type="zone_entry", subject="person", zone="gate")], ZONES)


def test_unknown_class_raises():
    with pytest.raises(ValueError):
        engine(["person"], [FastRule(type="object_presence", subject="dog")])


def test_empty_vehicle_classes_raises():
    with pytest.raises(ValueError):
        engine(["person"], [FastRule(type="collision_ttc", subject="person")])


def test_dwell_time_in_zone():
    eng = engine(["person"], [FastRule(type="dwell_time", subject="person", zone="dock", min_duration_sec=2.0)],
                 ZONES, fps=10.0)
    hits = run(eng, [[person(1, [100, 500, 160, 700])]] * 30, fps=10.0)
    assert first_hit(hits, 10.0) == pytest.approx(2.0)


# ---------------------------------------------------------------- abandoned_object

def _bag_frames(seconds, fps, owner_until, drift_per_3s=0.0, seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(int(seconds * fps)):
        t = i / fps
        dx = drift_per_3s * 30.0 * t / 3.0
        jx, jy = rng.normal(0, 1.0, 2)
        bag = obj(5, "backpack", [600 + dx + jx, 600 + jy, 630 + dx + jx, 630 + jy])
        tracks = [bag]
        if t < owner_until:
            tracks.append(person(1, [560, 450, 620, 640]))
        frames.append(tracks)
    return frames


def test_abandoned_object_with_jitter():
    eng = engine(["backpack", "person"], [FastRule(type="abandoned_object", subject="backpack", other="person")],
                 fps=10.0)
    hits = run(eng, _bag_frames(22, 10.0, owner_until=5.0), fps=10.0)
    t = first_hit(hits, 10.0)
    assert t is not None and 20.0 <= t <= 20.3
    assert hits[int(t * 10)][0].track_ids == (5,)


def test_abandoned_object_moving_bag():
    eng = engine(["backpack", "person"], [FastRule(type="abandoned_object", subject="backpack", other="person")],
                 fps=10.0)
    hits = run(eng, _bag_frames(25, 10.0, owner_until=0.0, drift_per_3s=0.3), fps=10.0)
    assert first_hit(hits, 10.0) is None


# ---------------------------------------------------------------- collisions

def _v1_pair_script():
    frames = []
    for f in range(10):
        frames.append([
            obj(1, "car", [100, 200, 160, 250], class_id=0, pos_3d=(-2.0, 0.0, 20.0), velocity_3d=(1.0, 0.0, 0.0)),
            obj(2, "car", [200 - f * 5, 200, 260 - f * 5, 250], class_id=0, pos_3d=(2.0 - f * 0.3, 0.0, 20.0),
                velocity_3d=(-3.0, 0.0, 0.0)),
        ])
    for f in range(10, 20):
        frames.append([
            obj(1, "car", [120, 200, 180, 250], class_id=0, pos_3d=(-0.5, 0.0, 20.0), velocity_3d=(0.2, 0.0, 0.0),
                acceleration_3d=(-4.0, 0.0, 0.0)),
            obj(2, "car", [140, 200, 200, 250], class_id=0, pos_3d=(0.2, 0.0, 20.2), velocity_3d=(-0.3, 0.0, 0.0),
                acceleration_3d=(5.0, 0.0, 0.0)),
        ])
    frames += [[] for _ in range(20, 45)]
    return frames


def test_collision_rule_matches_v1_detector():
    eng = engine(["car"], [FastRule(type="collision_ttc", subject="car")])
    hits = run(eng, _v1_pair_script())
    hit_frames = [i for i, h in enumerate(hits) if h]
    assert hit_frames and hit_frames[0] in (9, 10) and hit_frames[-1] == 19
    assert {h.track_ids for hs in hits for h in hs} == {(1, 2)}
    assert all(len(hs) == 1 for hs in hits if hs)


def test_dashcam_collision_ignores_saturated_depth():
    def at(depth):
        return [[{**o, "depth": depth, "pos_3d": (o["pos_3d"][0], 0.0, depth)} for o in f] for f in _v1_pair_script()]

    rule = [FastRule(type="collision_ttc", subject="car")]
    assert first_hit(run(engine(["car"], rule), at(58.0))) is None  # at the 60 m range limit: not a measurement
    assert first_hit(run(engine(["car"], rule), at(20.0))) is not None
    assert first_hit(run(engine(["car"], rule, max_depth_m=100.0), at(58.0))) is not None


def _cctv_crash_script(fps=30.0):
    frames = []
    rng = np.random.default_rng(1)
    for i in range(60):
        t = i / fps
        tc = min(t, 0.8)  # contact at about 0.74 s, both stopped at 0.8 s
        ax = 100 + 100 * tc  # 2 box heights (h = 50) per second
        bx = 290 - 100 * tc
        z = lambda: (0.0, 0.0, float(rng.uniform(1, 60)))  # nonsense depth
        frames.append([obj(1, "car", [ax, 300, ax + 60, 350], pos_3d=z()),
                       obj(2, "car", [bx, 300, bx + 60, 350], pos_3d=z())])
    return frames


def test_collision_cctv_uses_2d_rule():
    eng = engine(["car"], [FastRule(type="collision_ttc", subject="car")], mode="cctv")
    hits = run(eng, _cctv_crash_script())
    t = first_hit(hits)
    assert t is not None and 0.8 <= t <= 1.6
    assert {h.track_ids for hs in hits for h in hs} == {(1, 2)}


def test_collision_counts_vehicle_synonyms():
    # A compiled plan named its classes "suv" and "vehicle"; the detector labels boxes with those names.
    script = [[{**o, "class_name": n} for o, n in zip(f, ("suv", "vehicle"))] for f in _cctv_crash_script()]
    eng = engine(["car", "suv", "vehicle"], [FastRule(type="collision_ttc", subject="car")], mode="cctv")
    assert first_hit(run(eng, script)) is not None


def test_cctv_passing_cars_do_not_fire():
    # Overlapping boxes that keep moving (e.g. one car passing behind another) are not a crash.
    frames = []
    for i in range(60):
        ax = 100 + 4 * i
        bx = 300 - 4 * i
        frames.append([obj(1, "car", [ax, 300, ax + 60, 350]), obj(2, "car", [bx, 300, bx + 60, 350])])
    eng = engine(["car"], [FastRule(type="collision_ttc", subject="car")], mode="cctv")
    assert first_hit(run(eng, frames)) is None


# ---------------------------------------------------------------- speed and proximity

def _moving(bh_per_sec, n=45, h=100.0, fps=30.0):
    return [[person(1, [100 + bh_per_sec * h * i / fps, 100, 140 + bh_per_sec * h * i / fps, 100 + h])]
            for i in range(n)]


def test_rapid_velocity_spike():
    rule = [FastRule(type="rapid_velocity_spike", subject="person")]
    assert first_hit(run(engine(["person"], rule), _moving(3.0))) is not None
    assert first_hit(run(engine(["person"], rule), _moving(2.0))) is None


def test_velocity_spike_needs_history():
    hits = run(engine(["person"], [FastRule(type="rapid_velocity_spike", subject="person")]), _moving(5.0))
    assert all(h == [] for h in hits[:10])  # first 0.3 s of a track


def test_normalized_speed():
    snap = {"box_history": [(i / 30, [10 * i, 0, 10 * i + 40, 100]) for i in range(16)]}
    assert normalized_speed(snap) == pytest.approx(3.0)
    assert normalized_speed({"box_history": snap["box_history"][:10]}) is None  # 0.3 s span
    grow = {"box_history": [(i / 30, [0, 0, 40, 100 + 5 * i]) for i in range(16)]}
    assert normalized_speed(grow) is None  # height changed > 30 %


def swaying(tid, x, i, still=False, **kw):
    """A person 100 px tall whose box (unless `still`) sways 10 px sideways every frame from frame 1."""
    dx = 0 if still else 10 * (i % 2)
    return person(tid, [x + dx, 200, x + 40 + dx, 300], age=30 + i, **kw)


MOVED_AT = 1 / 30  # the first frame with movement in the box history


def test_proximity_caps_pairs():
    crowd = [[swaying(k + 1, 400 + 15 * k, i) for k in range(10)] for i in range(45)]
    hits = run(engine(["person"], [FastRule(type="proximity_interaction", subject="person")]), crowd)
    assert all(h == [] for h in hits[:31])
    assert all(len(h) == 1 and h[0].track_ids == () for h in hits[31:])


def test_proximity_pair():
    pair = [[swaying(1, 400, i), swaying(2, 430, i), swaying(3, 900, i)] for i in range(40)]
    hits = run(engine(["person"], [FastRule(type="proximity_interaction", subject="person")]), pair)
    assert first_hit(hits) == pytest.approx(MOVED_AT + 1.0) and hits[-1][0].track_ids == (1, 2)


def test_proximity_still_people_never_fire():
    # Two people standing still side by side for 40 s: close, but nothing happens between them.
    still = [[swaying(1, 400, i, still=True), swaying(2, 430, i, still=True)] for i in range(1200)]
    rule = FastRule(type="proximity_interaction", subject="person")
    assert first_hit(run(engine(["person"], [rule]), still)) is None
    one_moves = [[swaying(1, 400, i), swaying(2, 430, i, still=True)] for i in range(40)]
    assert first_hit(run(engine(["person"], [rule]), one_moves)) == pytest.approx(MOVED_AT + 1.0)


def test_proximity_still_people_under_other_names_never_fire():
    # Compiled plans may name people "man" or "pedestrian"; they still need to move to interact.
    for name in ("man", "pedestrian"):
        still = [[{**swaying(1, 400, i, still=True), "class_name": name},
                  {**swaying(2, 430, i, still=True), "class_name": name}] for i in range(120)]
        rule = FastRule(type="proximity_interaction", subject=name)
        assert first_hit(run(engine([name], [rule]), still)) is None


def test_proximity_object_pair_needs_no_motion():
    # Only person-person pairs need motion: a still knife next to a still person still counts.
    frames = [[person(1, [400, 200, 440, 300], age=30), obj(2, "knife", [430, 250, 450, 270], age=30)]] * 40
    rule = FastRule(type="proximity_interaction", subject="knife", other="person")
    assert first_hit(run(engine(["person", "knife"], [rule]), frames)) == pytest.approx(1.0)


def test_proximity_needs_old_tracks():
    young = [[person(1, [400, 200, 440, 300], age=5), person(2, [430, 200, 470, 300], age=5)]] * 40
    assert first_hit(run(engine(["person"], [FastRule(type="proximity_interaction", subject="person")]),
                         young)) is None


# ---------------------------------------------------------------- presence and absence

def test_object_presence_duration():
    hits = run(engine(["dog"], [FastRule(type="object_presence", subject="dog")]), [[obj(1, "dog", [0, 0, 50, 50])]] * 30)
    assert first_hit(hits) == pytest.approx(0.5)


def test_object_absence_scene_level():
    frames = [[person(1, [0, 0, 50, 100])]] * 10 + [[]] * 200
    hits = run(engine(["person"], [FastRule(type="object_absence", subject="person")]), frames)
    t = first_hit(hits)
    # The track vanishes from the list at 10/30 s (no lost-track grace), then 5 s of absence.
    assert t == pytest.approx(10 / 30 + 5.0, abs=1e-6)
    assert hits[-1][0].track_ids == () and hits[-1][0].bbox == [0.0, 0.0, float(W), float(H)]


def test_absence_counts_recently_lost_tracks_as_present():
    lost = [[person(1, [0, 0, 50, 100], time_since_update=k)] for k in range(1, 25)]  # lost for 0.8 s
    hits = run(engine(["person"], [FastRule(type="object_absence", subject="person", min_duration_sec=0)]), lost)
    assert all(h == [] for h in hits)


def test_gap_tolerance_in_seconds():
    rule = [FastRule(type="object_presence", subject="dog")]
    dog = [obj(1, "dog", [0, 0, 50, 50])]
    short_gap = [dog] * 7 + [[]] * 2 + [dog] * 20  # 20 fps: last seen 0.30 s, back at 0.45 s (gap 0.15 s)
    assert first_hit(run(engine(["dog"], rule, fps=20.0), short_gap, fps=20.0), 20.0) == pytest.approx(0.5)
    long_gap = [dog] * 7 + [[]] * 5 + [dog] * 20  # back at 0.60 s (gap 0.30 s) → restarts
    assert first_hit(run(engine(["dog"], rule, fps=20.0), long_gap, fps=20.0), 20.0) == pytest.approx(1.1)


def test_dashcam_collision_forgets_old_contacts():
    """The v1 detector keeps a contact frame for every pair that ever touched; on a live run that only grows."""
    eng = engine(["car"], [FastRule(type="collision_ttc", subject="car")])
    det = eng._collision[0]
    det._last_contact_frame.update({(1, 2): 10, (7, 8): 300, (3, 4): 400, (5, 6): 405})
    det.active_events[(5, 6)] = SimpleNamespace(end_frame=405)  # still in an event: its contact frame decides when the event ends
    eng._step = 409  # the next evaluate is processed frame 410
    eng.evaluate([], 410 / 30.0, 820)
    assert det._last_contact_frame == {(3, 4): 400, (5, 6): 405}


def test_dashcam_collision_counts_processed_frames():
    """The v1 detector's windows are in frames at the processed rate; source indices skip at stride 2 or on drops."""
    eng = engine(["car"], [FastRule(type="collision_ttc", subject="car")], fps=30.0)
    det = eng._collision[0]
    seen = []
    real = det.process_frame
    det.process_frame = lambda tracks, frame_id, t: seen.append(frame_id) or real(tracks, frame_id, t)
    for k, src_idx in enumerate([0, 2, 4, 9, 11]):  # stride 2 from a 60 fps file, then a drop
        eng.evaluate([], k / 30.0, src_idx)
    assert seen == [0, 1, 2, 3, 4]
