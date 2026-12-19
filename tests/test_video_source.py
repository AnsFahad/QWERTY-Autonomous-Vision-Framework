"""
Regression tests for adapting the pipeline to real video sources.
"""
import numpy as np
import pytest
from qwerty.config import QwertyConfig
from qwerty.pipeline.live_engine import LiveInferenceEngine


def _engine(native: bool) -> LiveInferenceEngine:
    config = QwertyConfig()
    config.yolo.device = "cpu"
    config.use_cpp_backend = native
    return LiveInferenceEngine(config)


@pytest.mark.parametrize("native", [True, False])
def test_source_resolution_and_fps_reach_tracker(native):
    engine = _engine(native)
    engine.configure_source(1280, 720, 60.0)

    # Object in the image centre, approaching at 10 m/s, sampled at 60 FPS
    for f in range(60):
        det = {"bbox": [620.0, 340.0, 660.0, 380.0], "score": 0.9, "class_id": 2, "depth": 40.0 - 10.0 * f / 60}
        track = engine.tracker.update([det], f)

    x, y, _ = track[0]["pos_3d"]
    assert abs(x) < 0.01 and abs(y) < 0.01
    assert track[0]["velocity_3d"][2] == pytest.approx(-10.0, abs=0.5)


def test_no_invented_detections_on_real_footage():
    engine = _engine(True)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (200, 80, 50)  # plain blue, no vehicles
    assert engine.detector.detect(frame) == []
