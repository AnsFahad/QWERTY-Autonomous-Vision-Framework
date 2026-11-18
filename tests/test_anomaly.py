"""
Unit tests for QWERTY Anomaly Detection Engine.
"""
import pytest
from qwerty.config import AnomalyConfig, TrackerConfig, CameraConfig
from qwerty.tracking.tracker import TrajectoryTracker
from qwerty.anomaly.detector import AnomalyDetector

def test_sudden_braking_detection():
    """Verify that rapid deceleration triggers SUDDEN_BRAKING."""
    cfg = AnomalyConfig(max_braking_deceleration=4.0, restricted_zones=[])
    detector = AnomalyDetector(cfg, prefer_native=True)
    tracker = TrajectoryTracker(TrackerConfig(min_hits=2), CameraConfig(), prefer_native=True)

    # Move vehicle fast forward for 8 frames
    anoms = []
    z = 25.0
    for f in range(8):
        z -= 0.6  # High speed: ~18 m/s
        d = [{"bbox": [200.0, 200.0, 250.0, 250.0], "score": 0.9, "class_id": 2, "depth": z}]
        tracks = tracker.update(d, f)
        a = detector.analyze(tracks, f, 640.0, 480.0, native_tracker=tracker._backend)
        anoms.extend(a)

    # Frame 8 & 9: Emergency brake (speed abruptly drops)
    z -= 0.05
    d = [{"bbox": [200.0, 200.0, 250.0, 250.0], "score": 0.9, "class_id": 2, "depth": z}]
    tracks = tracker.update(d, 8)
    a = detector.analyze(tracks, 8, 640.0, 480.0, native_tracker=tracker._backend)
    anoms.extend(a)

    types = [x["type_name"] for x in anoms]
    assert "SUDDEN_BRAKING" in types

def test_critical_ttc_hazard():
    """Verify that approaching object with low TTC triggers CRITICAL_TTC_HAZARD."""
    cfg = AnomalyConfig(critical_ttc_seconds=2.0, restricted_zones=[])
    detector = AnomalyDetector(cfg, prefer_native=True)
    tracker = TrajectoryTracker(TrackerConfig(min_hits=2), CameraConfig(), prefer_native=True)

    anoms = []
    # Fast approaching oncoming car: depth 8.0 meters closing at 6.0 m/s -> TTC = 1.33s < 2.0s
    z = 10.0
    for f in range(6):
        z -= 0.35  # Fast closure (~10.5 m/s)
        d = [{"bbox": [300.0, 220.0, 350.0, 260.0], "score": 0.9, "class_id": 2, "depth": z}]
        tracks = tracker.update(d, f)
        a = detector.analyze(tracks, f, 640.0, 480.0, native_tracker=tracker._backend)
        anoms.extend(a)

    types = [x["type_name"] for x in anoms]
    assert "CRITICAL_TTC_HAZARD" in types

def test_restricted_zone_intrusion():
    """Verify that entering a restricted geofence polygon triggers ZONE_INTRUSION."""
    cfg = AnomalyConfig()
    detector = AnomalyDetector(cfg, prefer_native=True)
    detector.add_restricted_zone("RESTRICTED_LANE", [(0.3, 0.3), (0.7, 0.3), (0.7, 0.9), (0.3, 0.9)])

    tracker = TrajectoryTracker(TrackerConfig(min_hits=1), CameraConfig(), prefer_native=True)

    # Box inside restricted zone (center x=320, foot y=350)
    d = [{"bbox": [300.0, 300.0, 340.0, 350.0], "score": 0.9, "class_id": 2, "depth": 15.0}]
    tracks = tracker.update(d, 0)
    anoms = detector.analyze(tracks, 0, 640.0, 480.0, native_tracker=tracker._backend)

    types = [x["type_name"] for x in anoms]
    assert "ZONE_INTRUSION" in types
