"""
QWERTY: Autonomous Vision Framework
Live computer vision inference framework for automated anomaly detection.
Combining C++, YOLO models, and depth estimation for autonomy.
"""

import os

# Keep ultralytics from installing packages at run time; set before any ultralytics import.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

__version__ = "1.0.0"

from qwerty.config import (
    QwertyConfig,
    CameraConfig,
    YOLOConfig,
    DepthConfig,
    TrackerConfig,
    AnomalyConfig,
)
from qwerty.models.yolo_detector import YOLODetector
from qwerty.models.depth_estimator import DepthEstimator
from qwerty.tracking.tracker import TrajectoryTracker, StandardSingleStepTracker
from qwerty.anomaly.detector import AnomalyDetector
from qwerty.pipeline.live_engine import LiveInferenceEngine
from qwerty.visualization.visualizer import Visualizer
from qwerty.collision import CarCollisionDetector, VideoCollisionAnalyzer, CollisionEvent

__all__ = [
    "QwertyConfig",
    "CameraConfig",
    "YOLOConfig",
    "DepthConfig",
    "TrackerConfig",
    "AnomalyConfig",
    "YOLODetector",
    "DepthEstimator",
    "TrajectoryTracker",
    "StandardSingleStepTracker",
    "AnomalyDetector",
    "LiveInferenceEngine",
    "Visualizer",
    "CarCollisionDetector",
    "VideoCollisionAnalyzer",
    "CollisionEvent",
]
