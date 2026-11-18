"""
Unit tests for QWERTY Trajectory Tracker & Historical IoU State Association.
"""
import pytest
import numpy as np
from qwerty.config import TrackerConfig, CameraConfig
from qwerty.tracking.tracker import TrajectoryTracker, compute_box_iou

def test_box_iou_exact():
    box1 = [10.0, 10.0, 50.0, 50.0]
    box2 = [10.0, 10.0, 50.0, 50.0]
    iou = compute_box_iou(box1, box2)
    assert abs(iou - 1.0) < 1e-5

def test_box_iou_disjoint():
    box1 = [0.0, 0.0, 10.0, 10.0]
    box2 = [20.0, 20.0, 30.0, 30.0]
    iou = compute_box_iou(box1, box2)
    assert iou == 0.0

def test_tracker_continuity_under_occlusion():
    """Verify that Historical IoU tracker maintains Track ID across 2 dropped frames."""
    cfg = TrackerConfig(max_age=15, min_hits=2, historical_decay=0.88)
    cam = CameraConfig()
    tracker = TrajectoryTracker(cfg, cam, prefer_native=True)

    # Frame 0: detection appears
    d0 = [{"bbox": [100.0, 200.0, 150.0, 250.0], "score": 0.9, "class_id": 2, "depth": 15.0}]
    t0 = tracker.update(d0, 0)

    # Frame 1: matched
    d1 = [{"bbox": [102.0, 200.0, 152.0, 250.0], "score": 0.9, "class_id": 2, "depth": 14.8}]
    t1 = tracker.update(d1, 1)
    assert len(t1) >= 1
    track_id = t1[0]["id"]

    # Frame 2 & 3: Dropped due to occlusion (empty detections)
    _ = tracker.update([], 2)
    _ = tracker.update([], 3)

    # Frame 4: Object re-emerges near historical location
    d4 = [{"bbox": [106.0, 200.0, 156.0, 250.0], "score": 0.9, "class_id": 2, "depth": 14.2}]
    t4 = tracker.update(d4, 4)
    assert len(t4) >= 1
    assert t4[0]["id"] == track_id, "Historical IoU Tracker should preserve ID across occlusions"

def test_tracker_kinematics_smoothed():
    """Verify that velocity is computed smoothly without wild acceleration spikes."""
    cfg = TrackerConfig(max_age=15, min_hits=2)
    tracker = TrajectoryTracker(cfg, CameraConfig(), prefer_native=True)

    tracks = []
    for f in range(10):
        # Move vehicle steadily along Z
        d = [{"bbox": [200.0, 200.0, 250.0, 250.0], "score": 0.9, "class_id": 2, "depth": 20.0 - f * 0.1}]
        ts = tracker.update(d, f)
        if ts:
            tracks.append(ts[0])

    assert len(tracks) > 5
    last_t = tracks[-1]
    # Check velocity is negative (moving closer)
    assert last_t["velocity_3d"][2] < 0.0
    # Acceleration should be low under steady motion
    assert abs(last_t["acceleration_3d"][2]) < 6.0
