"""
Configuration module for QWERTY: Autonomous Vision Framework
"""
from dataclasses import dataclass, field
from typing import List, Tuple

@dataclass
class CameraConfig:
    fx: float = 700.0   # Focal length x in pixels
    fy: float = 700.0   # Focal length y in pixels
    cx: float = 320.0   # Principal point x
    cy: float = 240.0   # Principal point y
    width: int = 640
    height: int = 480
    target_fps: int = 30

@dataclass
class YOLOConfig:
    model_name: str = "yolov8n.pt"  # nano model for >= 30 FPS live throughput
    confidence_threshold: float = 0.40
    iou_threshold: float = 0.45
    device: str = "cuda"            # 'cuda' or 'cpu'
    half_precision: bool = True     # FP16 inference for high FPS on CUDA
    classes: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 5, 7]) # person, bicycle, car, motorcycle, bus, truck
    synthetic_fallback: bool = False  # colour-blob detector, only for the synthetic test feeds

@dataclass
class DepthConfig:
    enabled: bool = True
    method: str = "fast_monocular"  # 'fast_monocular', 'midas', or 'geometric'
    model_type: str = "MiDaS_small" # Lightweight depth model
    min_depth: float = 0.5          # meters
    max_depth: float = 60.0         # meters
    temporal_smoothing: float = 0.75

@dataclass
class TrackerConfig:
    max_age: int = 15               # Max frames to coast before track termination
    min_hits: int = 3               # Minimum detections before track confirmation
    iou_threshold: float = 0.30     # IoU threshold for spatial association
    historical_decay: float = 0.88  # Temporal decay parameter for historical IoU states
    history_window: int = 15        # Sliding window length of historical states
    depth_weight: float = 0.25      # Weight of depth similarity in cost matrix
    max_depth_variance: float = 3.5 # Maximum allowable depth delta (meters)

@dataclass
class AnomalyConfig:
    max_braking_deceleration: float = 4.5  # m/s^2 (emergency braking)
    max_swerve_angle_deg: float = 38.0      # degrees trajectory deviation
    min_swerve_speed: float = 1.2           # m/s required to trigger swerve check
    critical_ttc_seconds: float = 2.2       # Time-to-collision warning threshold
    stationary_frame_threshold: int = 40    # frames stationary in active flow
    stationary_speed_thresh: float = 0.3    # m/s considered stopped
    min_stability_to_alert: float = 0.35    # stability gating threshold (+45% false alarm suppression)
    restricted_zones: List[Tuple[str, List[Tuple[float, float]]]] = field(
        default_factory=lambda: [
            ("LANE_CORRIDOR", [(0.30, 0.95), (0.70, 0.95), (0.60, 0.45), (0.40, 0.45)])
        ]
    )

@dataclass
class QwertyConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    yolo: YOLOConfig = field(default_factory=YOLOConfig)
    depth: DepthConfig = field(default_factory=DepthConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    anomaly: AnomalyConfig = field(default_factory=AnomalyConfig)
    use_cpp_backend: bool = True
