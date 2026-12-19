"""
Unit tests for Car-to-Car Collision Detection and Timestamp Extraction.
"""
import pytest
from qwerty.collision.collision_detector import format_timestamp, CarCollisionDetector, CollisionEvent
from qwerty.collision.video_analyzer import VideoCollisionAnalyzer
from scripts.generate_synthetic_stream import generate_synthetic_collision_feed
from qwerty.config import QwertyConfig

def test_format_timestamp():
    assert format_timestamp(0.0) == "00:00.000"
    assert format_timestamp(3.456) == "00:03.456"
    assert format_timestamp(65.123) == "01:05.123"
    assert format_timestamp(3665.500) == "01:01:05.500"

def test_pairwise_collision_event():
    """Verify that overlapping vehicles with closing speed trigger a CollisionEvent with correct timestamps."""
    fps = 30.0
    detector = CarCollisionDetector(fps=fps, min_impact_speed_kmh=2.0)

    # Frame 0 to 9: Two cars driving towards each other
    for f in range(10):
        t_sec = f / fps
        t1 = {
            "id": 1,
            "class_id": 2, # car
            "status": 1,
            "bbox": [100.0, 200.0, 160.0, 250.0],
            "pos_3d": (-2.0, 0.0, 20.0),
            "velocity_3d": (1.0, 0.0, 0.0),
            "acceleration_3d": (0.0, 0.0, 0.0),
        }
        t2 = {
            "id": 2,
            "class_id": 2, # car
            "status": 1,
            "bbox": [200.0 - f * 5, 200.0, 260.0 - f * 5, 250.0],
            "pos_3d": (2.0 - f * 0.3, 0.0, 20.0),
            "velocity_3d": (-3.0, 0.0, 0.0),
            "acceleration_3d": (0.0, 0.0, 0.0),
        }
        detector.process_frame([t1, t2], f, t_sec)

    # Frame 10 to 18: Collision contact (bounding boxes interpenetrate)
    for f in range(10, 20):
        t_sec = f / fps
        t1 = {
            "id": 1,
            "class_id": 2,
            "status": 1,
            "bbox": [120.0, 200.0, 180.0, 250.0],
            "pos_3d": (-0.5, 0.0, 20.0),
            "velocity_3d": (0.2, 0.0, 0.0),
            "acceleration_3d": (-4.0, 0.0, 0.0),
        }
        t2 = {
            "id": 2,
            "class_id": 2,
            "status": 1,
            "bbox": [140.0, 200.0, 200.0, 250.0], # 40px overlap!
            "pos_3d": (0.2, 0.0, 20.2),
            "velocity_3d": (-0.3, 0.0, 0.0),
            "acceleration_3d": (5.0, 0.0, 0.0), # impulse acceleration
        }
        detector.process_frame([t1, t2], f, t_sec)

    # Frame 20 to 40: Vehicles separate/halt
    for f in range(20, 45):
        t_sec = f / fps
        detector.process_frame([], f, t_sec)

    events = detector.finalize(45)
    assert len(events) >= 1
    ev = events[0]
    assert ev.car_a_id == 1
    assert ev.car_b_id == 2
    assert ev.start_frame in (9, 10)
    assert ev.start_timestamp in ("00:00.300", "00:00.333")
    assert ev.end_frame >= 19
    assert ev.impact_speed_kmh > 0.0

def test_video_analyzer_collision_feed():
    """Verify that VideoCollisionAnalyzer accurately detects collisions from a video feed."""
    config = QwertyConfig()
    config.yolo.device = "cpu"
    config.yolo.synthetic_fallback = True
    analyzer = VideoCollisionAnalyzer(config=config, fps=30.0)

    # Run on synthetic collision feed (200 frames)
    feed = generate_synthetic_collision_feed(total_frames=200)
    events = analyzer.analyze(feed, max_frames=200, display=False)

    assert len(events) >= 1, "Should detect the simulated car-to-car collision"
    ev = events[0]
    # Collision in generator occurs around frame 136 (~00:04.533)
    assert 130 <= ev.start_frame <= 145
    assert ev.impact_time_sec >= 4.0
    assert "00:04" in ev.start_timestamp or "00:05" in ev.start_timestamp
