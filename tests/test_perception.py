"""Perception: detector + tracker + depth -> track snapshots in the standard shape."""

from __future__ import annotations

import numpy as np
import pytest

from qwerty.config import SearchConfig
from qwerty.models.depth_estimator import DepthEstimator
from qwerty.perception import Perception
from qwerty.video_source import TimedFrame

REQUIRED_KEYS = {"id", "class_id", "status", "bbox", "score", "pos_3d", "velocity_3d", "acceleration_3d", "age",
                 "hits", "time_since_update", "stability_score", "history", "depth", "class_name", "box_history"}


class FakeDetector:
    """Returns one moving person box per frame; `script` can override per call."""

    def __init__(self, script=None):
        self.model = object()
        self.calls = 0
        self.resets = 0
        self.script = script

    def _box(self, i):
        x = 100 + 5 * i
        return [float(x), 100.0, float(x + 40), 200.0]

    def _dets(self, with_id):
        i = self.calls
        self.calls += 1
        if self.script is not None:
            dets = self.script(i)
        else:
            dets = [{"bbox": self._box(i), "score": 0.9, "class_id": 0, "class_name": "person", "track_id": 1}]
        if not with_id:
            dets = [{k: v for k, v in d.items() if k != "track_id"} for d in dets]
        return dets

    def track(self, frame):
        return self._dets(True)

    def detect(self, frame):
        return self._dets(False)

    def reset_tracking(self):
        self.resets += 1


class SpyDepth(DepthEstimator):
    def __init__(self):
        super().__init__(method="fast_monocular", device="cpu")
        self.shapes = []
        self.fys = []

    def estimate_depth_map(self, frame):
        self.shapes.append(frame.shape[:2])
        self.fys.append(self.fy)
        return np.full(frame.shape[:2], 7.0, np.float32)


def tf(i, t=None, size=(480, 640)):
    return TimedFrame(np.zeros((*size, 3), np.uint8), i / 30 if t is None else t, i)


def make_perception(tracker="bytetrack", detector=None, depth=None, **fast):
    cfg = SearchConfig()
    cfg.fast.tracker = tracker
    for k, v in fast.items():
        setattr(cfg.fast, k, v)
    cfg.base.yolo.device = "cpu"
    return Perception(cfg, ["person"], detector=detector or FakeDetector(), depth=depth or SpyDepth())


@pytest.mark.parametrize("tracker", ["bytetrack", "historical_iou"])
def test_snapshot_has_standard_shape(tracker):
    p = make_perception(tracker)
    p.configure(640, 480, 30.0)
    snap = [p.step(tf(i, t=i / 30)) for i in range(5)][-1][0]
    assert REQUIRED_KEYS <= snap.keys() and snap["class_name"] == "person"
    assert snap["box_history"][-1] == (pytest.approx(4 / 30), snap["bbox"])
    assert snap["status"] == 1 and snap["time_since_update"] == 0 and snap["depth"] == pytest.approx(7.0)


def test_bytetrack_kinematics_follow_motion():
    p = make_perception()
    p.configure(640, 480, 30.0)
    for i in range(10):
        snaps = p.step(tf(i))
    s = snaps[0]
    assert s["hits"] == 10 and s["age"] == 10 and s["velocity_3d"][0] > 0
    assert len(s["history"]) == 10 and s["history"][0] == s["pos_3d"]  # newest first, as in v1


def test_box_history_window():
    p = make_perception()
    p.configure(640, 480, 30.0)
    for i in range(150):
        snaps = p.step(tf(i))
    hist = snaps[0]["box_history"]
    assert hist[-1][0] - hist[0][0] <= 3.0 and hist[-1][0] == pytest.approx(149 / 30)
    assert all(b[0] > a[0] for a, b in zip(hist, hist[1:]))


def test_lost_track_becomes_status_2_then_removed():
    det = FakeDetector(script=lambda i: [] if i >= 5 else
                       [{"bbox": [100.0, 100.0, 140.0, 200.0], "score": 0.9, "class_id": 0, "track_id": 3}])
    p = make_perception(detector=det)
    p.configure(640, 480, 30.0)
    for i in range(6):
        snaps = p.step(tf(i))
    assert snaps[0]["status"] == 2 and snaps[0]["time_since_update"] == 1
    assert len(snaps[0]["box_history"]) == 5  # no entry for a frame without a measurement
    for i in range(6, 5 + 16 + 1):
        snaps = p.step(tf(i))
    assert snaps == []


def test_reset_clears_state():
    det = FakeDetector()
    p = make_perception(detector=det)
    p.configure(640, 480, 30.0)
    for i in range(5):
        p.step(tf(i))
    p.reset()
    assert det.resets == 1
    snap = p.step(tf(0))[0]  # ByteTrack reports only confirmed tracks: no extra hits needed
    assert snap["id"] == 1 and snap["hits"] == 1 and snap["status"] == 1 and len(snap["box_history"]) == 1


def test_historical_iou_still_waits_for_min_hits():
    p = make_perception("historical_iou", detector=FakeDetector())
    p.configure(640, 480, 30.0)
    assert p.step(tf(0)) == [] and p.step(tf(1)) == []
    assert p.step(tf(2))[0]["status"] == 1


def test_depth_downscaled_but_boxes_original_coords():
    depth = SpyDepth()
    det = FakeDetector(script=lambda i: [{"bbox": [600.0, 300.0, 700.0, 500.0], "score": 0.9, "class_id": 0,
                                          "track_id": 1}])
    p = make_perception(detector=det, depth=depth)
    p.configure(1280, 720, 30.0)
    snap = [p.step(tf(i, size=(720, 1280))) for i in range(3)][-1][0]
    assert depth.shapes[-1] == (360, 640)
    assert depth.fys[-1] == pytest.approx(1280 * 700 / 640 * 0.5)
    assert snap["bbox"] == [600.0, 300.0, 700.0, 500.0] and snap["depth"] == pytest.approx(7.0)


def test_configure_sets_intrinsics_from_processed_fps():
    p = make_perception()
    p.configure(1280, 720, 29.97)
    assert p.cam.fx == pytest.approx(1400.0) and p.cam.cx == 640 and p.cam.target_fps == pytest.approx(29.97)


def test_synthetic_detector_without_model_uses_historical_iou():
    det = FakeDetector()
    det.model = None
    p = make_perception("bytetrack", detector=det)
    assert p.mode == "historical_iou"


def test_stitcher_keeps_the_id_through_a_bytetrack_switch():
    from qwerty.tracking.stitcher import IdStitcher

    def script(i):
        x = float(100 + 2 * i)
        tid = 1 if i < 6 else 9
        return [{"bbox": [x, 100.0, x + 40, 200.0], "score": 0.9, "class_id": 0, "class_name": "person",
                 "track_id": tid}]

    p = Perception(SearchConfig(), ["person"], detector=FakeDetector(script))
    p.stitcher = IdStitcher()
    p.configure(640, 480, 30.0)
    frame = np.zeros((480, 640, 3), np.uint8)
    for i in range(10):
        tracks = p.step(TimedFrame(frame, i / 30, i))
    [t] = tracks
    assert t["id"] == 1 and t["hits"] == 10 and len(t["box_history"]) == 10


def test_track_seen_again_after_a_gap_is_confirmed_again():
    det = FakeDetector(script=lambda i: [] if i == 3 else
                       [{"bbox": [100.0, 100.0, 140.0, 200.0], "score": 0.9, "class_id": 0, "track_id": 3}])
    p = make_perception(detector=det)
    p.configure(640, 480, 30.0)
    statuses = [p.step(tf(i))[0]["status"] for i in range(5)]
    assert statuses == [1, 1, 1, 2, 1]
