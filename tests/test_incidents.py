"""Incident log: episodes, buffered updates, cross-mode merge, reports."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from qwerty.fast_path import Candidate, EpisodeUpdate
from qwerty.incidents import IncidentLog
from qwerty.schemas import Incident, IncidentVerdict
from qwerty.semantic_jobs import VerifiedResult
from qwerty.video_source import TimedFrame

_next = iter(range(1, 10_000))


def frame(t, i=0):
    return TimedFrame(np.full((48, 64, 3), 100, np.uint8), t, i)


def result(mode="fast_rule", label="collision", tracks=(1, 2), t=5.0, start=None, end=None, conf=0.9,
           severity="high", status="vlm_verified", anomaly=True, rejected=False, key=None, strip_n=3,
           similarity=None, error=None):
    if key is None:
        key = {"fast_rule": lambda: ("fast_rule", 0, tuple(tracks)), "visual_match": lambda: ("visual_match", tracks[0]),
               "semantic_action": lambda: ("semantic_action", label)}[mode]()
    strip = [frame(t - 0.5 + 0.5 * k, k) for k in range(strip_n)]
    c = Candidate(candidate_id=next(_next), mode=mode, anomaly_type=label, track_ids=tuple(tracks), episode_key=key,
                  t_sec=t, start_sec=t if start is None else start, end_sec=end, frame_idx=int(t * 30),
                  bbox=[10.0, 10.0, 30.0, 30.0], detail="d", strip=strip, similarity=similarity)
    v = IncidentVerdict(is_anomaly=anomaly, mode=mode, anomaly_type=label, severity=severity, confidence=conf,
                        reasoning="r", evidence_timestamp="00:05.000", verification_status=status)
    return VerifiedResult(c, v, np.zeros((20, 20, 3), np.uint8), rejected, error)


def log(tmp_path, gap=2.0, sem_gap=3.0):
    return IncidentLog(tmp_path, gap, sem_gap)


def lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def test_merges_close_hits_into_one_episode(tmp_path):
    L = log(tmp_path)
    for t in (4.8, 5.3, 6.4):
        L.add(result(t=t))
    incs = L.finalise()
    assert len(incs) == 1 and isinstance(incs[0], Incident)
    assert incs[0].start_sec == 4.8 and incs[0].end_sec == 6.4
    assert incs[0].start_timestamp == "00:04.800" and incs[0].end_timestamp == "00:06.400"


def test_far_hits_are_separate_episodes(tmp_path):
    L = log(tmp_path)
    L.add(result(t=1.0))
    L.on_episode(EpisodeUpdate(("fast_rule", 0, (1, 2)), "exit", 1.2))
    L.add(result(t=9.0))
    incs = L.finalise()
    assert [(i.incident_id, i.start_sec) for i in incs] == [(1, 1.0), (2, 9.0)]


def test_updates_extend_end(tmp_path):
    L = log(tmp_path)
    L.add(result(t=3.0))
    key = ("fast_rule", 0, (1, 2))
    for t in np.arange(3.5, 9.01, 0.5):
        L.on_episode(EpisodeUpdate(key, "update", float(t)))
    L.on_episode(EpisodeUpdate(key, "exit", 9.0))
    incs = L.finalise()
    assert len(incs) == 1 and incs[0].start_sec == 3.0 and incs[0].end_sec == 9.0


def test_update_before_verification_buffered(tmp_path):
    L = log(tmp_path)
    key = ("fast_rule", 0, (1, 2))
    L.on_episode(EpisodeUpdate(key, "update", 4.0))
    L.on_episode(EpisodeUpdate(key, "update", 7.5))
    L.on_episode(EpisodeUpdate(key, "exit", 7.5))
    assert L.finalise() == []  # updates without a verified candidate report nothing
    L2 = log(tmp_path / "b")
    L2.on_episode(EpisodeUpdate(key, "update", 4.0))
    L2.on_episode(EpisodeUpdate(key, "update", 7.5))
    L2.add(result(t=3.0))
    incs = L2.finalise()
    assert len(incs) == 1 and incs[0].end_sec == 7.5


def test_rejected_drops_buffered_updates(tmp_path):
    L = log(tmp_path)
    key = ("fast_rule", 0, (1, 2))
    L.on_episode(EpisodeUpdate(key, "update", 4.0))
    L.add(result(t=3.0, anomaly=False, rejected=True))
    assert L.finalise() == [] and L._pending == {}


def test_cross_mode_merge(tmp_path):
    L = log(tmp_path)
    L.add(result(mode="fast_rule", label="collision", tracks=(1, 2), t=4.6, conf=0.9))
    L.on_episode(EpisodeUpdate(("fast_rule", 0, (1, 2)), "exit", 5.5))
    L.add(result(mode="semantic_action", label="Collision", tracks=(), t=5.0, start=4.0, end=6.0, conf=0.8,
                 strip_n=4))
    incs = L.finalise()
    assert len(incs) == 1
    i = incs[0]
    assert i.also_detected_by == ["semantic_action"] and i.verdict.mode == "fast_rule"
    assert i.start_sec == 4.0 and i.end_sec == 6.0 and i.track_ids == [1, 2]


def test_cross_mode_needs_same_type_and_tracks(tmp_path):
    L = log(tmp_path)
    L.add(result(mode="fast_rule", label="collision", tracks=(1, 2), t=4.6))
    L.add(result(mode="visual_match", label="visual_match", tracks=(1,), t=4.8))
    L.add(result(mode="semantic_action", label="fight", tracks=(), t=5.0))
    assert len(L.finalise()) == 3


def test_cross_mode_needs_shared_track(tmp_path):
    L = log(tmp_path)
    L.add(result(mode="fast_rule", label="visual_match", tracks=(1, 2), t=4.6))
    L.add(result(mode="visual_match", label="visual_match", tracks=(7,), t=4.8))
    assert len(L.finalise()) == 2
    L2 = log(tmp_path / "b")
    L2.add(result(mode="fast_rule", label="visual_match", tracks=(1, 2), t=4.6))
    L2.add(result(mode="visual_match", label="visual_match", tracks=(1,), t=4.8))
    assert len(L2.finalise()) == 1


def test_unverified_loses_to_verified_in_merge(tmp_path):
    L = log(tmp_path)
    L.add(result(mode="fast_rule", label="collision", t=5.0, conf=0.5, severity="medium",
                 status="unverified_deterministic_fallback"))
    L.add(result(mode="semantic_action", label="collision", tracks=(), t=5.2, conf=0.4, strip_n=4))
    i = L.finalise()[0]
    assert i.verdict.verification_status == "vlm_verified" and i.verdict.mode == "semantic_action"
    assert i.also_detected_by == ["fast_rule"]


def test_semantic_scans_merge_at_interval(tmp_path):
    L = log(tmp_path, gap=2.0, sem_gap=1.5 * 2.0)
    for t in (10.0, 12.03, 14.06):
        L.add(result(mode="semantic_action", label="fight", tracks=(), t=t, strip_n=4))
    incs = L.finalise()
    assert len(incs) == 1 and incs[0].start_sec == 10.0 and incs[0].end_sec == 14.06
    L2 = log(tmp_path / "b", gap=2.0, sem_gap=3.0)
    for t in (10.0, 14.0):
        L2.add(result(mode="semantic_action", label="fight", tracks=(), t=t, strip_n=4))
    assert len(L2.finalise()) == 2


def test_out_of_order_scans_make_one_incident(tmp_path):
    # Arrival order of a real run with two scans in flight: 15-18 s came back before 11-14 s.
    L = log(tmp_path, gap=2.0, sem_gap=3.0)
    for start, end in ((2.08, 4.0), (3.04, 5.92), (5.12, 8.0), (9.12, 12.0), (15.04, 17.92), (11.04, 13.92)):
        L.add(result(mode="semantic_action", label="fight", tracks=(), t=start, start=start, end=end, strip_n=4))
    incs = L.finalise()
    assert [(i.start_sec, i.end_sec) for i in incs] == [(2.08, 17.92)]
    assert incs[0].incident_id == 1 and incs[0].also_detected_by == []


def test_same_mode_merge_needs_same_type_tracks_and_gap(tmp_path):
    L = log(tmp_path)
    L.add(result(mode="semantic_action", label="fight", tracks=(), t=5.0, start=5.0, end=7.0, strip_n=4))
    L.add(result(mode="semantic_action", label="collision", tracks=(), t=6.0, start=6.0, end=8.0, strip_n=4))
    assert len(L.finalise()) == 2
    L2 = log(tmp_path / "b")
    L2.add(result(mode="fast_rule", label="collision", tracks=(1, 2), t=5.0))
    L2.add(result(mode="fast_rule", label="collision", tracks=(3, 4), t=5.2))
    assert len(L2.finalise()) == 2
    L3 = log(tmp_path / "c", sem_gap=3.0)
    L3.add(result(mode="semantic_action", label="fight", tracks=(), t=10.0, start=10.0, end=12.0, strip_n=4))
    L3.add(result(mode="semantic_action", label="fight", tracks=(), t=2.0, start=2.0, end=4.0, strip_n=4))
    assert len(L3.finalise()) == 2  # 6 s apart, out of order: still separate


def test_overlapping_scans_of_one_event_family_merge(tmp_path):
    # A real fight run: the scan model named part of the same fight "attack".
    L = log(tmp_path, gap=2.0, sem_gap=3.0)
    L.add(result(mode="semantic_action", label="fight", tracks=(), t=2.08, start=2.08, end=17.92, conf=0.8,
                 strip_n=4))
    L.add(result(mode="semantic_action", label="attack", tracks=(), t=6.08, start=6.08, end=8.0, conf=0.7,
                 strip_n=4))
    incs = L.finalise()
    assert [(i.start_sec, i.end_sec, i.verdict.anomaly_type) for i in incs] == [(2.08, 17.92, "fight")]
    # Same family but apart in time: two events.
    L2 = log(tmp_path / "b", gap=2.0, sem_gap=3.0)
    L2.add(result(mode="semantic_action", label="fight", tracks=(), t=2.0, start=2.0, end=4.0, strip_n=4))
    L2.add(result(mode="semantic_action", label="assault", tracks=(), t=5.0, start=5.0, end=7.0, strip_n=4))
    assert len(L2.finalise()) == 2


def test_a_rule_and_a_scan_of_one_event_family_merge_when_they_overlap(tmp_path):
    # A real fight run: the people-close rule and the scan reported the same moment under different names.
    L = log(tmp_path)
    L.add(result(mode="fast_rule", label="person_interaction", tracks=(3, 4), t=27.148, start=27.064, end=30.108,
                 conf=0.8, severity="medium"))
    L.add(result(mode="semantic_action", label="fight", tracks=(), t=29.399, start=28.148, end=30.025, conf=0.85,
                 severity="medium", strip_n=4))
    incs = L.finalise()
    assert [(i.verdict.anomaly_type, i.start_sec, i.end_sec) for i in incs] == [("fight", 27.064, 30.108)]
    assert incs[0].also_detected_by == ["fast_rule"] and incs[0].track_ids == [3, 4]


def test_a_rule_and_a_scan_of_one_family_stay_apart_without_overlap(tmp_path):
    L = log(tmp_path, gap=2.0)
    L.add(result(mode="fast_rule", label="person_interaction", tracks=(3, 4), t=20.0, start=20.0, end=22.0))
    L.add(result(mode="semantic_action", label="fight", tracks=(), t=23.0, start=23.0, end=25.0, strip_n=4))
    assert len(L.finalise()) == 2  # within the merge gap, but not the same moment


def test_a_rule_and_a_scan_of_different_families_stay_apart(tmp_path):
    L = log(tmp_path)
    L.add(result(mode="fast_rule", label="collision", tracks=(1, 2), t=5.0, start=4.0, end=7.0))
    L.add(result(mode="semantic_action", label="fight", tracks=(), t=5.0, start=4.5, end=6.5, strip_n=4))
    assert len(L.finalise()) == 2


def test_peak_is_highest_confidence_times_severity(tmp_path):
    L = log(tmp_path)
    L.add(result(t=5.0, conf=0.9, severity="low"))
    L.add(result(t=5.5, conf=0.6, severity="critical"))
    L.add(result(t=6.0, conf=0.95, severity="medium"))
    i = L.finalise()[0]
    assert i.peak_sec == 5.5 and i.verdict.severity == "critical" and i.peak_timestamp == "00:05.500"


def test_rejected_go_to_rejected_jsonl(tmp_path):
    L = log(tmp_path)
    L.add(result(t=5.0, anomaly=False, rejected=True))
    assert L.finalise() == []
    rows = lines(tmp_path / "rejected.jsonl")
    assert len(rows) == 1 and rows[0]["mode"] == "fast_rule" and rows[0]["verdict"]["is_anomaly"] is False
    assert rows[0]["track_ids"] == [1, 2] and rows[0]["timestamp"] == "00:05.000"


def test_snapshots_written_when_episode_opens(tmp_path):
    L = log(tmp_path)
    L.add(result(t=5.0))
    L.add(result(mode="visual_match", label="visual_match", tracks=(7,), t=8.0, strip_n=1, similarity=0.8))
    incs = L.finalise()
    rule, match = incs
    assert [Path(p).name for p in rule.snapshot_paths] == ["1_before.jpg", "1_during.jpg", "1_after.jpg"]
    assert [Path(p).name for p in match.snapshot_paths] == ["2_during.jpg"] and match.similarity == 0.8
    for i in incs:
        assert all((tmp_path / p).is_file() for p in i.snapshot_paths)
        assert i.montage_path and (tmp_path / i.montage_path).is_file()
    assert any(p.name.startswith("ep") for p in (tmp_path / "snapshots").iterdir())  # live lines still use them


def test_incidents_jsonl_written_on_close(tmp_path):
    L = log(tmp_path)
    key = ("fast_rule", 0, (1, 2))
    L.add(result(t=1.0))
    L.on_episode(EpisodeUpdate(key, "exit", 1.5))
    assert not (tmp_path / "incidents.jsonl").exists() or lines(tmp_path / "incidents.jsonl") == []
    L.add(result(mode="semantic_action", label="fight", tracks=(), t=6.0, strip_n=4))  # time moves past the gap
    rows = lines(tmp_path / "incidents.jsonl")
    assert len(rows) == 1 and rows[0]["start_sec"] == 1.0 and rows[0]["end_sec"] == 1.5
    L.finalise()
    assert len(lines(tmp_path / "incidents.jsonl")) == 2


def test_reports_written(tmp_path):
    L = log(tmp_path)
    L.add(result(t=5.0))
    incs = L.finalise()
    L.write_reports({"frames": 10, "interrupted": False})
    for name in ("incidents.json", "incidents.csv", "incidents.jsonl", "summary.json"):
        assert (tmp_path / name).is_file(), name
    with open(tmp_path / "incidents.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert "start_timestamp" in rows[0] and rows[0]["anomaly_type"] == "collision" and len(rows) == 1
    data = json.loads((tmp_path / "incidents.json").read_text())
    assert data[0]["incident_id"] == incs[0].incident_id
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["frames"] == 10 and summary["incidents"] == 1 and summary["rejected"] == 0


def test_csv_neutralises_formulas(tmp_path):
    L = log(tmp_path)
    r = result(t=5.0)
    r.verdict = r.verdict.model_copy(update={"reasoning": "=HYPERLINK(\"http://x\")"})
    L.add(r)
    L.finalise()
    L.write_reports({})
    with open(tmp_path / "incidents.csv", newline="") as f:
        row = next(csv.DictReader(f))
    assert row["reasoning"].startswith("'=")


def test_print_report(tmp_path, capsys):
    L = log(tmp_path)
    L.add(result(t=5.0))
    L.finalise()
    L.print_report()
    out = capsys.readouterr().out
    assert "collision" in out and "00:05.000" in out and "vlm_verified" in out
    L2 = log(tmp_path / "b")
    L2.finalise()
    L2.print_report()
    assert "No incidents" in capsys.readouterr().out


def test_finalise_idempotent(tmp_path):
    L = log(tmp_path)
    L.add(result(t=5.0))
    a = L.finalise()
    b = L.finalise()
    assert [i.incident_id for i in a] == [i.incident_id for i in b] == [1]
    assert len(lines(tmp_path / "incidents.jsonl")) == 1


def test_bookkeeping_stays_small_on_a_long_run(tmp_path):
    """A live run sees thousands of episodes; only open ones and recent buffered updates may be held."""
    L = log(tmp_path)
    n = 300
    for k in range(n):
        t = 10.0 * k
        key = ("fast_rule", 0, (k, k + 1))
        L.add(result(tracks=(k, k + 1), t=t, key=key, strip_n=1))
        L.on_episode(EpisodeUpdate(key, "exit", t + 0.5))
        L.on_episode(EpisodeUpdate(("fast_rule", 0, (-k, -k - 1)), "update", t + 1.0))  # never verified
        if k:
            L.on_episode(EpisodeUpdate(("fast_rule", 0, (k - 1, k)), "update", t + 1.0))  # after it was written
    assert len(L._live) <= 2 and len(L._by_key) <= 2
    assert len(L._pending) <= 2 * (300 // 10) + 2  # updates kept for about 5 minutes of video
    assert len(lines(tmp_path / "incidents.jsonl")) == n - 1
    assert len(L.finalise()) == n


def test_live_lines_keep_working_paths_after_finalise(tmp_path):
    L = log(tmp_path)
    L.add(result(t=5.0))
    L.on_episode(EpisodeUpdate(("fast_rule", 0, (1, 2)), "exit", 5.5))
    L.add(result(tracks=(3, 4), t=20.0, key=("fast_rule", 0, (3, 4))))  # closes the first episode
    live = lines(tmp_path / "incidents.jsonl")
    assert live and live[0]["snapshot_paths"]
    L.finalise()
    for row in lines(tmp_path / "incidents.jsonl"):
        assert all((tmp_path / p).is_file() for p in row["snapshot_paths"]), row["snapshot_paths"]


def test_one_object_seen_by_the_detector_and_the_scans_is_one_incident(tmp_path):
    # A real "a black SUV" run on a CCTV clip: the parked SUV was reported five times under two names.
    L = log(tmp_path, gap=2.0, sem_gap=3.0)
    scan = dict(mode="semantic_action", label="suv_detected", tracks=(), severity="low", strip_n=4)
    L.add(result(**scan, t=4.003, start=2.002, end=4.003, conf=0.95))
    L.add(result(mode="fast_rule", label="detect_suv", tracks=(5,), t=6.255, start=6.172, end=28.107, conf=1.0,
                 severity="low"))
    L.add(result(**scan, t=11.384, start=10.133, end=16.013, conf=0.9))
    L.add(result(**scan, t=22.143, start=20.142, end=24.020, conf=1.0))
    L.add(result(**scan, t=28.148, start=28.148, end=30.025, conf=1.0))
    incs = L.finalise()
    assert [(i.start_sec, i.end_sec) for i in incs] == [(2.002, 30.025)]
    assert incs[0].track_ids == [5]


def test_different_tracked_objects_of_one_kind_stay_apart(tmp_path):
    # A real "how many cars" run: overlapping rows for tracks 1, 3 and 7 are three different cars.
    L = log(tmp_path)
    for track, start, end in ((1, 0.5, 34.0), (3, 0.58, 19.8), (7, 5.2, 8.9)):
        L.add(result(mode="fast_rule", label="car", tracks=(track,), t=start, start=start, end=end))
    L.add(result(mode="semantic_action", label="car_detected", tracks=(), t=6.0, start=6.0, end=8.0, strip_n=4))
    assert len(L.finalise()) == 3  # the untracked scan joins one of them; the three cars stay apart


def test_scans_of_one_object_far_apart_stay_apart(tmp_path):
    L = log(tmp_path, gap=2.0, sem_gap=3.0)
    L.add(result(mode="semantic_action", label="suv_detected", tracks=(), t=2.0, start=2.0, end=4.0, strip_n=4))
    L.add(result(mode="semantic_action", label="detect_suv", tracks=(), t=12.0, start=12.0, end=14.0, strip_n=4))
    assert len(L.finalise()) == 2
