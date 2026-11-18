"""
End-to-End integration test for the QWERTY Live Vision Inference Pipeline.
"""
import pytest
import numpy as np
from qwerty.config import QwertyConfig
from qwerty.pipeline.live_engine import LiveInferenceEngine
from scripts.generate_synthetic_stream import create_synthetic_road_frame

def test_pipeline_single_frame_process():
    config = QwertyConfig()
    config.yolo.device = "cpu"  # Ensure deterministic CPU test
    engine = LiveInferenceEngine(config)

    frame = create_synthetic_road_frame(640, 480)
    rendered, info = engine.process_frame(frame)

    assert rendered is not None
    assert rendered.shape == (480, 640, 3)
    assert info["frame_id"] == 1
    assert "latencies_ms" in info
    assert "YOLO" in info["latencies_ms"]
    assert "Depth" in info["latencies_ms"]
    assert "Tracker" in info["latencies_ms"]
    assert "Anomaly" in info["latencies_ms"]

def test_pipeline_multi_frame_fps():
    """Verify inference pipeline operates steadily across multiple frames."""
    config = QwertyConfig()
    config.yolo.device = "cpu"
    engine = LiveInferenceEngine(config)

    frame = create_synthetic_road_frame(640, 480)
    for _ in range(10):
        rendered, info = engine.process_frame(frame)

    assert engine.frame_count == 10
    assert engine.fps > 0.0
