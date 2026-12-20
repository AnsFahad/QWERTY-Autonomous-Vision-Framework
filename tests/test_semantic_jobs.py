"""Scan gating, VLM job construction and verdict mapping (no threads)."""

import time
import numpy as np
import pytest

from qwerty.config import SemanticConfig
from qwerty.fast_path import Candidate
from qwerty.schemas import DetectionPlan, MatchVerdict, ModelVerdict
from qwerty.semantic_jobs import (SYSTEM_PROMPT, Job, ScanGate, VerifiedResult, build_scan_job, build_verify_job,
                                  map_result, snap_label)
from qwerty.video_source import TimedFrame
from qwerty.vlm_client import VLMResult

FPS = 30.0
INSTRUCTION = ("Judge only what is visible. Answer with tile numbers, not times. "
               "Set is_anomaly true only when the event described under 'What to look for' itself is visible. "
               "If evidence is insufficient, set is_anomaly false.")


def plan(labels=("fight",), scan=True, prompt="p"):
    return DetectionPlan(prompt=prompt, yolo_classes=["person"], fast_rules=[], needs_semantic_scan=scan,
                         vlm_rubric="People fighting in public.", event_labels=list(labels), source="keyword_fallback")


def tf(i, value=90, size=(480, 640), t=None):
    return TimedFrame(np.full((*size, 3), value, np.uint8), i / FPS if t is None else t, i)


def person(tid, bbox, tsu=0, hist=None):
    return {"id": tid, "class_name": "person", "bbox": [float(v) for v in bbox], "time_since_update": tsu,
            "box_history": hist or []}


def result(value=None, error=None):
    return VLMResult(value=value, error=error, model="m", stop_reason=None, input_tokens=0, output_tokens=0,
                     cost_usd=0.0, latency_sec=0.0)


def verdict(**kw):
    base = dict(is_anomaly=True, anomaly_type="Fighting", severity="high", confidence=0.9, reasoning="two people",
                evidence_tile=3, first_tile=2, last_tile=4)
    return ModelVerdict(**{**base, **kw})


def rule_candidate(strip=None):
    strip = strip or [tf(0, t=1.0), tf(15, t=1.5), tf(30, t=2.0)]
    return Candidate(candidate_id=1, mode="fast_rule", anomaly_type="collision", track_ids=(1, 2),
                     episode_key=("fast_rule", 0, (1, 2)), t_sec=1.5, start_sec=1.4, frame_idx=15,
                     bbox=[300, 220, 340, 260], detail="ttc", strip=strip)


def match_candidate():
    return Candidate(candidate_id=2, mode="visual_match", anomaly_type="visual_match", track_ids=(5,),
                     episode_key=("visual_match", 5), t_sec=3.0, start_sec=3.0, frame_idx=90,
                     bbox=[300, 220, 340, 260], detail="sim", strip=[tf(90, t=3.0)], similarity=0.8)


def scan_job(trigger="motion", times=(10.0, 10.8, 11.6, 12.4)):
    ring = [tf(i, t=t) for i, t in enumerate(times)]
    job = build_scan_job(ring, {}, plan(), window_sec=3.0)
    job.trigger = trigger
    return job


# ---------------------------------------------------------------- gating

def gate_run(frames_fn, seconds=60, cfg=None, tracks_fn=lambda i: []):
    g = ScanGate(cfg or SemanticConfig())
    out = []
    for i in range(int(seconds * FPS)):
        trig = g.due(frames_fn(i), tracks_fn(i))
        if trig:
            out.append((i / FPS, trig))
    return out


def test_static_scene_only_heartbeats():
    got = gate_run(lambda i: tf(i))
    assert [(round(t, 3), k) for t, k in got] == [(0.0, "heartbeat"), (30.0, "heartbeat")]


def test_motion_trigger():
    # The scene changes at 10.0 s; the next check (every 2 s) compares with 0.5 s earlier.
    got = gate_run(lambda i: tf(i, value=90 if i < 300 else 200), seconds=20)
    assert (10.0, "motion") in [(round(t, 3), k) for t, k in got]
    assert all(k != "motion" for t, k in got if t >= 12.0)  # steady again


def test_motion_between_checks_triggers():
    # Movement from 1.0 to 1.3 s; both check instants (0 s, 2 s) and 1.5 s are still.
    got = gate_run(lambda i: tf(i, value=200 if 30 <= i < 40 else 90), seconds=3)
    assert [(round(t, 3), k) for t, k in got] == [(0.0, "heartbeat"), (2.0, "motion")]


def test_close_pair_moving_between_checks_is_an_interaction():
    burst = lambda i: moving(i) if 33 <= i < 45 else tf(i)
    got = gate_run(burst, seconds=3, tracks_fn=CLOSE_PAIR)
    assert [(round(t, 3), k) for t, k in got] == [(0.0, "heartbeat"), (2.0, "interaction")]


def test_track_lost_at_the_check_still_counts_for_its_window():
    box = (300, 200, 340, 280)
    seen = lambda i: [person(1, list(box))] if 30 <= i < 50 else []  # lost again before the 2 s check
    got = gate_run(lambda i: moving(i, box) if 30 <= i < 50 else tf(i), seconds=3, tracks_fn=seen)
    assert [(round(t, 3), k) for t, k in got] == [(0.0, "heartbeat"), (2.0, "motion")]


def test_checks_only_every_sample_interval():
    g = ScanGate(SemanticConfig(sample_interval_sec=2.0, heartbeat_sec=0.0))
    trig = [g.due(tf(i), []) for i in range(120)]
    assert [i for i, k in enumerate(trig) if k] == [0, 60]


def moving(i, box=(100, 100, 210, 250), size=(480, 640), orig_size=None):
    """A still grey frame whose `box` (x1, y1, x2, y2, frame pixels) changes brightness every frame."""
    f = tf(i, size=size)
    x1, y1, x2, y2 = box
    f.frame[y1:y2, x1:x2] = (i * 7) % 256
    f.orig_size = orig_size
    return f


CLOSE_PAIR = lambda i: [person(1, [100, 100, 150, 250]), person(2, [160, 100, 210, 250])]  # dist 60 / h 150


def test_interaction_trigger_needs_the_pair_to_move():
    got = gate_run(moving, seconds=5, tracks_fn=CLOSE_PAIR)
    # No thumbnail is 0.5 s old at the first check, so that one is the heartbeat.
    assert [(round(t, 3), k) for t, k in got] == [(0.0, "heartbeat"), (2.0, "interaction"), (4.0, "interaction")]
    far = lambda i: [person(1, [100, 100, 150, 250]), person(2, [400, 100, 450, 250])]
    assert "interaction" not in [k for _, k in gate_run(moving, seconds=5, tracks_fn=far)]
    lost = lambda i: [person(1, [100, 100, 150, 250]), person(2, [160, 100, 210, 250], tsu=3)]
    assert "interaction" not in [k for _, k in gate_run(moving, seconds=5, tracks_fn=lost)]


def test_close_pair_under_other_person_names_is_an_interaction():
    men = lambda i: [{**p, "class_name": "man"} for p in CLOSE_PAIR(i)]
    got = gate_run(moving, seconds=3, tracks_fn=men)
    assert [(round(t, 3), k) for t, k in got] == [(0.0, "heartbeat"), (2.0, "interaction")]


def test_still_close_pair_only_heartbeats():
    got = gate_run(lambda i: tf(i), tracks_fn=CLOSE_PAIR)
    assert [(round(t, 3), k) for t, k in got] == [(0.0, "heartbeat"), (30.0, "heartbeat")]


def test_motion_inside_a_small_track_box_triggers():
    box = (300, 200, 340, 280)  # 40 x 80 px of a 640 x 480 frame: whole-frame motion stays far below threshold
    one = lambda i: [person(1, list(box))]
    got = gate_run(lambda i: moving(i, box), seconds=5, tracks_fn=one)
    assert [(round(t, 3), k) for t, k in got] == [(0.0, "heartbeat"), (2.0, "motion"), (4.0, "motion")]


def test_motion_without_a_track_there_is_ignored():
    got = gate_run(lambda i: moving(i, (300, 200, 340, 280)), seconds=5)
    assert [k for _, k in got] == ["heartbeat"]


def test_track_boxes_in_source_pixels_on_a_downscaled_frame():
    # Frame downscaled by 2; tracks still use source (1280 x 960) pixels.
    f = lambda i: moving(i, (150, 100, 170, 140), size=(480, 640), orig_size=(1280, 960))
    one = lambda i: [person(1, [300, 200, 340, 280])]
    assert [k for _, k in gate_run(f, seconds=5, tracks_fn=one)] == ["heartbeat", "motion", "motion"]
    elsewhere = lambda i: [person(1, [900, 600, 940, 680])]
    assert [k for _, k in gate_run(f, seconds=5, tracks_fn=elsewhere)] == ["heartbeat"]


def test_speed_trigger():
    def fast(i):
        t = i / FPS
        hist = [(t - k / FPS, [100 + 300 * (t - k / FPS), 100, 150 + 300 * (t - k / FPS), 200]) for k in range(15, -1, -1)]
        return [person(1, hist[-1][1], hist=hist)]  # 3 box heights per second
    got = gate_run(lambda i: tf(i), seconds=3, tracks_fn=fast)
    assert [k for _, k in got] == ["speed"] * 2


# ---------------------------------------------------------------- jobs

def test_scan_job_has_four_tiles_with_timestamps():
    ring = [tf(i, t=i / 8) for i in range(80)]  # 10 s of ring at 8 fps
    tracks = {79: [person(1, [10, 10, 60, 110])]}
    job = build_scan_job(ring, tracks, plan(), window_sec=3.0)
    assert isinstance(job, Job) and job.kind == "scan" and job.candidate is None
    assert len(job.tiles) == 4 and job.tiles[0].t_sec >= ring[-1].t_sec - 3.0 - 1e-9
    assert job.tiles[-1] is ring[-1]
    assert job.image.shape == (768, 1024, 3)
    for n, tile in enumerate(job.tiles, 1):
        mm, ss = divmod(tile.t_sec, 60)
        assert f"{n}" in job.text and f"[{int(mm):02d}:{ss:06.3f}]" in job.text
    assert "People fighting in public." in job.text and "fight" in job.text and INSTRUCTION in job.text
    assert "scan" in job.text


def _scan_text(labels, prompt="p"):
    return build_scan_job([tf(i, t=i / 8) for i in range(24)], None, plan(labels, prompt=prompt), 3.0).text


def test_look_alikes_are_excluded_only_for_the_events_they_mimic():
    crash = _scan_text(("collision",))
    assert "a near miss" in crash and "a skid or swerve without contact" in crash and "play" not in crash
    fight = _scan_text(("fight",))
    assert "people standing or walking together" in fight and "play or sport" in fight and "near miss" not in fight
    # A search for the look-alike itself is never told to answer no.
    assert "not that event" not in _scan_text(("near_miss",), prompt="near misses between cars and cyclists")
    assert "not that event" not in _scan_text(("group_walking",), prompt="a group of people walking together")
    asked = _scan_text(("collision",), prompt="collisions or near misses")
    assert "a near miss" not in asked and "a skid or swerve without contact" in asked


def test_system_prompt_is_stable_public_safety():
    assert "public-safety" in SYSTEM_PROMPT.lower() or "public safety" in SYSTEM_PROMPT.lower()
    assert "{" not in SYSTEM_PROMPT  # no per-call formatting: it stays cacheable


def test_verify_job_uses_zoom_montage():
    c = rule_candidate()
    job = build_verify_job(c, plan())
    assert job.kind == "verify_rule" and job.candidate is c
    assert [t.frame_idx for t in job.tiles] == [0, 15, 15, 30]
    assert job.image.shape == (768, 1024, 3)
    assert "collision" in job.text and INSTRUCTION in job.text and "[00:01.500]" in job.text


def test_verify_match_job_is_side_by_side():
    ref = np.full((200, 100, 3), 30, np.uint8)
    job = build_verify_job(match_candidate(), plan(), reference=ref)
    assert job.kind == "verify_match" and job.image.shape == (384, 1024, 3)
    assert [t.frame_idx for t in job.tiles] == [90] and "TARGET" in job.text


# ---------------------------------------------------------------- mapping

def test_tile_to_time_mapping():
    job = scan_job()
    r = map_result(job, result(verdict()), plan(), True)
    assert isinstance(r, VerifiedResult) and not r.rejected and r.error is None
    v = r.verdict
    assert v.verification_status == "vlm_verified" and v.mode == "semantic_action"
    assert v.evidence_timestamp == "00:11.600"  # tile 3
    c = r.candidate
    assert c.start_sec == 10.8 and c.end_sec == 12.4 and c.t_sec == 11.6
    assert c.track_ids == () and c.episode_key == ("semantic_action", "fight") and c.anomaly_type == "fight"
    assert r.montage is job.image


def test_reversed_tiles_are_ordered():
    r = map_result(scan_job(), result(verdict(first_tile=4, last_tile=1)), plan(), True)
    assert r.candidate.start_sec == 10.0 and r.candidate.end_sec == 12.4


def test_scan_label_snapped():
    assert snap_label("Fighting", ["fight"]) == "fight"
    assert snap_label("dance", ["fight"]) == "other"
    assert snap_label("FIGHT", ["fight", "theft"]) == "fight"
    assert snap_label("thef", ["fight", "theft"]) == "theft"
    assert snap_label("", ["fight"]) == "other"
    assert snap_label("two people fighting near the bus stop", ["fight", "theft"]) == "fight"  # substring only


def test_rule_verdict_keeps_candidate_type():
    job = build_verify_job(rule_candidate(), plan())
    r = map_result(job, result(verdict(anomaly_type="crash", evidence_tile=4)), plan(), True)
    assert r.verdict.anomaly_type == "collision" and r.verdict.mode == "fast_rule"
    assert r.verdict.evidence_timestamp == "00:02.000" and r.candidate is job.candidate


def test_match_verdict_mapping():
    job = build_verify_job(match_candidate(), plan(), reference=np.zeros((50, 50, 3), np.uint8))
    r = map_result(job, result(MatchVerdict(is_match=True, confidence=0.8, reasoning="same")), plan(), True)
    assert r.verdict.is_anomaly and r.verdict.anomaly_type == "visual_match" and r.verdict.mode == "visual_match"
    assert r.verdict.evidence_timestamp == "00:03.000" and not r.rejected
    r2 = map_result(job, result(MatchVerdict(is_match=False, confidence=0.8, reasoning="no")), plan(), True)
    assert r2.rejected and not r2.verdict.is_anomaly


def test_unchecked_close_call_match_has_low_confidence():
    # A close call was sent to the VLM because similarity alone could not decide it; unchecked, it must
    # not look as sure as a clear match.
    ref = np.zeros((50, 50, 3), np.uint8)
    clear = map_result(build_verify_job(match_candidate(), plan(), reference=ref), result(error="timeout"), plan(),
                       True)
    close = match_candidate()
    close.close_call = True
    near = map_result(build_verify_job(close, plan(), reference=ref), result(error="timeout"), plan(), True)
    assert (clear.verdict.confidence, clear.verdict.severity) == (0.5, "medium")
    assert (near.verdict.confidence, near.verdict.severity) == (0.3, "low")
    assert near.verdict.verification_status == "unverified_deterministic_fallback" and not near.rejected


def test_offline_motion_only_emits_nothing():
    for trig in ("motion", "heartbeat"):
        assert map_result(scan_job(trig), result(error="local_only"), plan(), True) is None
    assert map_result(scan_job(), result(verdict(is_anomaly=False)), plan(), True) is None


def test_offline_scan_with_interaction_is_unverified():
    for trig in ("interaction", "speed"):
        r = map_result(scan_job(trig), result(error="local_only"), plan(), True)
        assert r is not None and r.verdict.verification_status == "unverified_deterministic_fallback"
        assert r.verdict.mode == "semantic_action" and not r.rejected and r.error == "local_only"
        assert r.candidate.track_ids == () and r.candidate.start_sec == 10.0 and r.candidate.end_sec == 12.4


def test_online_scan_failures_are_skipped():
    for err in ("rate_limit", "budget", "timeout", "refusal", "invalid_output", "error:APIError"):
        for trig in ("interaction", "speed"):
            assert map_result(scan_job(trig), result(error=err), plan(), True) is None
    assert map_result(scan_job("interaction"), result(error="unavailable"), plan(), True) is not None


def test_offline_candidate_is_unverified():
    for err in ("unavailable", "timeout", "budget", "refusal"):
        r = map_result(build_verify_job(rule_candidate(), plan()), result(error=err), plan(), True)
        v = r.verdict
        assert v.is_anomaly and v.confidence == 0.5 and v.severity == "medium"
        assert v.reasoning == f"not verified: {err}" and v.verification_status == "unverified_deterministic_fallback"
        assert not r.rejected and r.error == err and v.anomaly_type == "collision"


def test_wrong_schema_value_is_unverified():
    job = build_verify_job(rule_candidate(), plan())
    r = map_result(job, result(MatchVerdict(is_match=True, confidence=1, reasoning="x")), plan(), True)
    assert r.verdict.verification_status == "unverified_deterministic_fallback" and r.error == "invalid_output"


def test_rejected_only_when_verified_negative():
    job = build_verify_job(rule_candidate(), plan())
    assert map_result(job, result(verdict(is_anomaly=False)), plan(), True).rejected
    assert not map_result(job, result(verdict(is_anomaly=True)), plan(), True).rejected
    assert not map_result(job, result(error="unavailable"), plan(), True).rejected
    assert not map_result(job, result(error="unavailable"), plan(), False).rejected
    kept = map_result(job, result(verdict(is_anomaly=False)), plan(), False)
    assert not kept.rejected and not kept.verdict.is_anomaly  # --no-verify keeps the model's opinion visible


def test_gate_stays_cheap_in_a_still_crowd():
    # 100 still people standing close together in a 1080p view: the gate runs on the per-frame loop.
    crowd = [person(n, [40 + 60 * (n % 10), 60 + 100 * (n // 10), 80 + 60 * (n % 10), 160 + 100 * (n // 10)])
             for n in range(100)]  # neighbours 0.6 box heights apart: every one is in close pairs
    frame = np.full((1080, 1920, 3), 90, np.uint8)
    g = ScanGate(SemanticConfig())
    worst = 0.0
    for i in range(int(4.5 * FPS)):
        t0 = time.perf_counter()
        g.due(TimedFrame(frame, i / FPS, i), crowd)
        worst = max(worst, time.perf_counter() - t0)
    assert worst < 0.025
