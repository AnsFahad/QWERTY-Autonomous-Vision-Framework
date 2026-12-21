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


# ---------------------------------------------------------------------------
# v2: prompt-driven video search
# ---------------------------------------------------------------------------
import copy
import os
from typing import Literal, Optional

DEFAULT_VLM_MODEL = "claude-opus-5-5"


@dataclass
class FastPathConfig:
    persistence_frames: int = 3
    gap_tolerance_sec: float = 0.2
    exit_hold_sec: float = 1.0
    cooldown_sec: float = 8.0
    min_depth_m: float = 0.5
    max_depth_m: float = 60.0
    max_depth_jump_m: float = 5.0
    strip_offset_sec: float = 0.5
    camera_mode: str = "dashcam"  # "dashcam" | "cctv"
    tracker: str = "bytetrack"  # "bytetrack" | "historical_iou"
    detector_weights: str = "yolov8s-world.pt"
    imgsz: int = 640
    track_conf: float = 0.1
    report_conf: float = 0.25
    track_buffer_scale: float = 0.5  # buffered IoU for ByteTrack: each box grows by this share per side
    vram_gb: float = 0.25  # detector + depth on the GPU (measured 0.16 GB at 640 px on a 4 GB card)
    half: bool = False
    depth_long_side: int = 640
    box_history_sec: float = 3.0


@dataclass
class MatcherConfig:
    every_k_frames: int = 10
    sim_threshold: float = 0.72
    ema_alpha: float = 0.4
    exit_margin: float = 0.05
    min_crop_px: int = 32
    margin: float = 0.05
    competitor_window_sec: float = 10.0
    min_competitors: int = 3
    solo_threshold: float = 0.85
    clip_model: str = "ViT-B-32"
    clip_pretrained: str = "laion2b_s34b_b79k"
    precision: str = "fp16"
    text_weight: float = 0.2
    verify_matches: bool = True
    cpu_below_free_vram_gb: float = 1.5


@dataclass
class SemanticConfig:
    sample_interval_sec: float = 2.0
    window_sec: float = 2.0  # equal to sample_interval_sec: back-to-back scan windows
    motion_threshold: float = 6.0
    heartbeat_sec: float = 30.0
    scan_queue_size: int = 4
    verify_queue_size: int = 64
    max_concurrent_calls: int = 2
    drain_timeout_sec: float = 120.0
    verify_wait_sec: float = 30.0
    # Recorded files can wait for the VLM, so their scans are kept instead of dropped. Each queued scan holds
    # its four tiles (about 6 MB at 1080p), so this bounds the memory a stalled VLM can tie up.
    file_scan_queue_size: int = 100
    file_scan_wait_sec: float = 60.0  # a scan from a recorded file waits this long for a call slot
    file_drain_sec_per_scan: float = 10.0  # extra time at the end of a recorded file, per scan still waiting
    ring_long_side: int = 960
    ring_fps: float = 8.0
    semantic_merge_factor: float = 1.5


@dataclass
class VLMConfig:
    model: str = field(default_factory=lambda: os.environ.get("QWERTY_VLM_MODEL") or DEFAULT_VLM_MODEL)
    scan_model: Optional[str] = None  # None: same as `model`
    # Asked once when a call fails with a rate limit, a server error or a timeout (for example a used-up quota).
    fallback_model: Optional[str] = field(default_factory=lambda: os.environ.get("QWERTY_VLM_FALLBACK_MODEL") or None)
    compiler_effort: str = "medium"
    verifier_effort: str = "low"
    scan_effort: str = "low"  # scans stay cheap in every preset
    budget_usd: float = 2.0
    verify_budget_share: float = 0.5
    max_calls_per_minute: int = 30
    verify_calls_per_min: int = 12
    compiler_timeout_sec: float = 60.0
    verifier_timeout_sec: float = 30.0
    max_tokens_compile: int = 8000
    max_tokens_verify: int = 3000
    max_retries: int = 1
    local_only: bool = False
    require_verification: bool = True


@dataclass
class CrashModelConfig:
    """Optional dashcam crash model (scripts/fetch_crash_model.py). Once installed it replaces the collision
    rule in dashcam collision searches; without it, or with QWERTY_CRASH_MODEL=0, the rule runs. On normal driving
    it still raises about 90 false alarms per hour (see README)."""
    enabled: bool = field(default_factory=lambda: os.environ.get("QWERTY_CRASH_MODEL", "").strip().lower()
                          not in ("0", "false", "no", "off"))
    weights: str = field(default_factory=lambda: os.environ.get("QWERTY_CRASH_WEIGHTS")
                         or os.path.join("models_cache", "crash_badas_open.safetensors"))
    threshold: float = 0.95  # window probability that raises an alarm, after the baseline below
    baseline_sec: float = 20.0  # scores count relative to the usual level of the last this many seconds; 0 = off
    stride_sec: float = 0.5  # one 2 s window scored every this many seconds
    batch: int = 4
    queue_size: int = 8  # windows waiting for the model; a live source drops beyond this
    file_wait_sec: float = 60.0  # a recorded file waits this long for a slot instead of dropping
    merge_sec: float = 3.0  # alarms closer than this are one incident
    half: bool = True  # fp16 on CUDA
    keep_sec: float = 12.0  # recent frames kept for snapshots


@dataclass
class SearchConfig:
    base: QwertyConfig = field(default_factory=QwertyConfig)
    fast: FastPathConfig = field(default_factory=FastPathConfig)
    matcher: MatcherConfig = field(default_factory=MatcherConfig)
    semantic: SemanticConfig = field(default_factory=SemanticConfig)
    vlm: VLMConfig = field(default_factory=VLMConfig)
    crash: CrashModelConfig = field(default_factory=CrashModelConfig)
    merge_gap_sec: float = 2.0
    process_fps: float = 30.0
    offline_only: bool = False
    out_dir: str = "runs"


def apply_preset(cfg: SearchConfig, name: Literal["fast", "balanced", "max"]) -> SearchConfig:
    """Return a deep copy of `cfg` with a quality preset applied."""
    out = copy.deepcopy(cfg)
    if name == "balanced":
        return out
    if name == "fast":
        out.fast.imgsz = 480
        out.matcher.every_k_frames = 15
        out.semantic.sample_interval_sec = 3.0
        out.semantic.window_sec = 3.0
        return out
    if name == "max":
        out.fast.detector_weights = "yolov8l-worldv2.pt"
        out.fast.imgsz = 1280
        out.fast.half = True
        out.fast.vram_gb = 0.5  # measured 0.40 GB at 1280 px, fp16
        out.matcher.every_k_frames = 5
        out.semantic.sample_interval_sec = 1.0
        out.semantic.window_sec = 1.0
        out.matcher.clip_model = "ViT-L-14"
        out.matcher.clip_pretrained = "laion2b_s32b_b82k"
        out.vlm.verifier_effort = "high"
        out.vlm.max_tokens_verify = 8000
        out.offline_only = True
        return out
    raise ValueError(f"unknown preset: {name!r}")
