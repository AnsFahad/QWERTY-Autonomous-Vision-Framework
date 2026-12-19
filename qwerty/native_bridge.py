"""
C-Types bridge connecting the Python runtime to the native C++ QWERTY engine.
Provides sub-millisecond execution for Historical IoU Tracking and Anomaly Detection.
"""
import ctypes
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
from dataclasses import dataclass

# Structure definitions matching C API exactly (pack=1)

class C_BoundingBox(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("x1", ctypes.c_float),
        ("y1", ctypes.c_float),
        ("x2", ctypes.c_float),
        ("y2", ctypes.c_float),
        ("score", ctypes.c_float),
        ("class_id", ctypes.c_int32),
    ]

class C_Detection(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("bbox", C_BoundingBox),
        ("depth", ctypes.c_float),
    ]

class C_Point3D(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("z", ctypes.c_float),
    ]

class C_TrackOutput(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("id", ctypes.c_int32),
        ("class_id", ctypes.c_int32),
        ("status", ctypes.c_int32),
        ("bbox", C_BoundingBox),
        ("pos_3d", C_Point3D),
        ("velocity_3d", C_Point3D),
        ("acceleration_3d", C_Point3D),
        ("age", ctypes.c_int32),
        ("hits", ctypes.c_int32),
        ("hit_streak", ctypes.c_int32),
        ("time_since_update", ctypes.c_int32),
        ("stability_score", ctypes.c_float),
        ("history_count", ctypes.c_int32),
        ("history_pts", C_Point3D * 20),
    ]

class C_AnomalyOutput(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("track_id", ctypes.c_int32),
        ("secondary_track_id", ctypes.c_int32),
        ("class_id", ctypes.c_int32),
        ("type", ctypes.c_int32),
        ("severity", ctypes.c_float),
        ("metric_value", ctypes.c_float),
        ("type_name", ctypes.c_char * 32),
        ("message", ctypes.c_char * 128),
        ("bbox", C_BoundingBox),
        ("location_3d", C_Point3D),
        ("frame_id", ctypes.c_int32),
    ]

class C_TrackerConfig(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("max_age", ctypes.c_int32),
        ("min_hits", ctypes.c_int32),
        ("iou_threshold", ctypes.c_float),
        ("historical_decay", ctypes.c_float),
        ("history_window", ctypes.c_int32),
        ("depth_weight", ctypes.c_float),
        ("max_depth_variance", ctypes.c_float),
        ("fx", ctypes.c_float),
        ("fy", ctypes.c_float),
        ("cx", ctypes.c_float),
        ("cy", ctypes.c_float),
    ]

class C_AnomalyConfig(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("max_braking_deceleration", ctypes.c_float),
        ("max_swerve_angle_deg", ctypes.c_float),
        ("min_swerve_speed", ctypes.c_float),
        ("critical_ttc_seconds", ctypes.c_float),
        ("stationary_frame_threshold", ctypes.c_int32),
        ("stationary_speed_thresh", ctypes.c_float),
        ("min_stability_to_alert", ctypes.c_float),
    ]


def _find_library() -> Optional[ctypes.CDLL]:
    """Locate and load the compiled qwerty_core dynamic library."""
    current_dir = Path(__file__).resolve().parent
    root_dir = current_dir.parent

    candidates = [
        root_dir / "build" / "qwerty_core.dll",
        current_dir / "qwerty_core.dll",
        root_dir / "build" / "libqwerty_core.so",
        current_dir / "libqwerty_core.so",
        current_dir / "libqwerty_core.dylib",
    ]

    for p in candidates:
        if p.exists():
            try:
                # Add directory to DLL search path on Windows
                if hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(str(p.parent))
                lib = ctypes.CDLL(str(p))
                return lib
            except Exception as e:
                print(f"[QWERTY Native Bridge] Warning loading {p}: {e}")
    return None

_LIB = _find_library()

if _LIB:
    # Setup function prototypes
    _LIB.qwerty_create_tracker.argtypes = [ctypes.POINTER(C_TrackerConfig)]
    _LIB.qwerty_create_tracker.restype = ctypes.c_void_p

    _LIB.qwerty_destroy_tracker.argtypes = [ctypes.c_void_p]
    _LIB.qwerty_destroy_tracker.restype = None

    _LIB.qwerty_reset_tracker.argtypes = [ctypes.c_void_p]
    _LIB.qwerty_reset_tracker.restype = None

    _LIB.qwerty_update_tracker.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(C_Detection),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(C_TrackOutput),
        ctypes.c_int32,
    ]
    _LIB.qwerty_update_tracker.restype = ctypes.c_int32

    _LIB.qwerty_set_camera.argtypes = [ctypes.c_void_p] + [ctypes.c_float] * 5
    _LIB.qwerty_set_camera.restype = None

    _LIB.qwerty_set_detector_fps.argtypes = [ctypes.c_void_p, ctypes.c_float]
    _LIB.qwerty_set_detector_fps.restype = None

    _LIB.qwerty_create_detector.argtypes = [ctypes.POINTER(C_AnomalyConfig)]
    _LIB.qwerty_create_detector.restype = ctypes.c_void_p

    _LIB.qwerty_destroy_detector.argtypes = [ctypes.c_void_p]
    _LIB.qwerty_destroy_detector.restype = None

    _LIB.qwerty_add_zone.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    _LIB.qwerty_add_zone.restype = None

    _LIB.qwerty_clear_zones.argtypes = [ctypes.c_void_p]
    _LIB.qwerty_clear_zones.restype = None

    _LIB.qwerty_analyze.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.POINTER(C_AnomalyOutput),
        ctypes.c_int32,
    ]
    _LIB.qwerty_analyze.restype = ctypes.c_int32


def has_native_engine() -> bool:
    """Return whether the native C++ library is loaded."""
    return _LIB is not None


class NativeTracker:
    """C++ Native Historical IoU Tracker Wrapper."""

    def __init__(self, config=None, camera_config=None):
        if not _LIB:
            raise RuntimeError("Native C++ library 'qwerty_core' is not available.")
        
        c_cfg = C_TrackerConfig()
        if config:
            c_cfg.max_age = config.max_age
            c_cfg.min_hits = config.min_hits
            c_cfg.iou_threshold = config.iou_threshold
            c_cfg.historical_decay = config.historical_decay
            c_cfg.history_window = config.history_window
            c_cfg.depth_weight = config.depth_weight
            c_cfg.max_depth_variance = config.max_depth_variance
        else:
            c_cfg.max_age = 15
            c_cfg.min_hits = 3
            c_cfg.iou_threshold = 0.30
            c_cfg.historical_decay = 0.88
            c_cfg.history_window = 15
            c_cfg.depth_weight = 0.25
            c_cfg.max_depth_variance = 3.5

        if camera_config:
            c_cfg.fx = camera_config.fx
            c_cfg.fy = camera_config.fy
            c_cfg.cx = camera_config.cx
            c_cfg.cy = camera_config.cy
        else:
            c_cfg.fx = 700.0
            c_cfg.fy = 700.0
            c_cfg.cx = 320.0
            c_cfg.cy = 240.0

        self._handle = _LIB.qwerty_create_tracker(ctypes.byref(c_cfg))
        if camera_config:
            self.set_camera(camera_config)
        self._max_tracks = 128
        self._out_buffer = (C_TrackOutput * self._max_tracks)()

    def __del__(self):
        if hasattr(self, "_handle") and self._handle and _LIB:
            _LIB.qwerty_destroy_tracker(self._handle)
            self._handle = None

    def set_camera(self, cam):
        """Apply camera intrinsics and source frame rate."""
        _LIB.qwerty_set_camera(self._handle, cam.fx, cam.fy, cam.cx, cam.cy, float(cam.target_fps))

    def reset(self):
        if self._handle:
            _LIB.qwerty_reset_tracker(self._handle)

    def update(self, detections: List[Dict[str, Any]], frame_id: int) -> List[Dict[str, Any]]:
        """Update tracker with list of detections: [{'bbox': [x1,y1,x2,y2], 'score': s, 'class_id': c, 'depth': z}]."""
        n_dets = len(detections)
        if n_dets > 0:
            in_buffer = (C_Detection * n_dets)()
            for i, d in enumerate(detections):
                box = d.get("bbox", [0, 0, 0, 0])
                in_buffer[i].bbox.x1 = float(box[0])
                in_buffer[i].bbox.y1 = float(box[1])
                in_buffer[i].bbox.x2 = float(box[2])
                in_buffer[i].bbox.y2 = float(box[3])
                in_buffer[i].bbox.score = float(d.get("score", 1.0))
                in_buffer[i].bbox.class_id = int(d.get("class_id", 0))
                in_buffer[i].depth = float(d.get("depth", 10.0))
            det_ptr = in_buffer
        else:
            det_ptr = None

        count = _LIB.qwerty_update_tracker(
            self._handle, det_ptr, n_dets, frame_id, self._out_buffer, self._max_tracks
        )

        tracks = []
        for i in range(count):
            out = self._out_buffer[i]
            pts = []
            for h in range(out.history_count):
                pts.append((out.history_pts[h].x, out.history_pts[h].y, out.history_pts[h].z))

            tracks.append({
                "id": out.id,
                "class_id": out.class_id,
                "status": out.status,
                "bbox": [out.bbox.x1, out.bbox.y1, out.bbox.x2, out.bbox.y2],
                "score": out.bbox.score,
                "pos_3d": (out.pos_3d.x, out.pos_3d.y, out.pos_3d.z),
                "velocity_3d": (out.velocity_3d.x, out.velocity_3d.y, out.velocity_3d.z),
                "acceleration_3d": (out.acceleration_3d.x, out.acceleration_3d.y, out.acceleration_3d.z),
                "age": out.age,
                "hits": out.hits,
                "hit_streak": out.hit_streak,
                "time_since_update": out.time_since_update,
                "stability_score": out.stability_score,
                "history": pts,
            })
        return tracks


class NativeAnomalyDetector:
    """C++ Native Anomaly Detection Engine Wrapper."""

    def __init__(self, config=None):
        if not _LIB:
            raise RuntimeError("Native C++ library 'qwerty_core' is not available.")

        c_cfg = C_AnomalyConfig()
        if config:
            c_cfg.max_braking_deceleration = config.max_braking_deceleration
            c_cfg.max_swerve_angle_deg = config.max_swerve_angle_deg
            c_cfg.min_swerve_speed = config.min_swerve_speed
            c_cfg.critical_ttc_seconds = config.critical_ttc_seconds
            c_cfg.stationary_frame_threshold = config.stationary_frame_threshold
            c_cfg.stationary_speed_thresh = config.stationary_speed_thresh
            c_cfg.min_stability_to_alert = config.min_stability_to_alert
        else:
            c_cfg.max_braking_deceleration = 4.5
            c_cfg.max_swerve_angle_deg = 38.0
            c_cfg.min_swerve_speed = 1.2
            c_cfg.critical_ttc_seconds = 2.2
            c_cfg.stationary_frame_threshold = 40
            c_cfg.stationary_speed_thresh = 0.3
            c_cfg.min_stability_to_alert = 0.35

        self._handle = _LIB.qwerty_create_detector(ctypes.byref(c_cfg))
        self._max_anomalies = 64
        self._out_buffer = (C_AnomalyOutput * self._max_anomalies)()

        # Register configured restricted zones
        if config and hasattr(config, "restricted_zones"):
            for name, pts in config.restricted_zones:
                self.add_zone(name, pts)

    def __del__(self):
        if hasattr(self, "_handle") and self._handle and _LIB:
            _LIB.qwerty_destroy_detector(self._handle)
            self._handle = None

    def add_zone(self, name: str, points: List[Tuple[float, float]], is_restricted: bool = True):
        flat_pts = []
        for x, y in points:
            flat_pts.extend([float(x), float(y)])
        arr = (ctypes.c_float * len(flat_pts))(*flat_pts)
        _LIB.qwerty_add_zone(
            self._handle, name.encode("utf-8"), arr, len(points), 1 if is_restricted else 0
        )

    def set_fps(self, fps: float):
        _LIB.qwerty_set_detector_fps(self._handle, float(fps))

    def analyze(self, native_tracker: NativeTracker, frame_id: int, width: float, height: float) -> List[Dict[str, Any]]:
        count = _LIB.qwerty_analyze(
            self._handle,
            native_tracker._handle,
            frame_id,
            float(width),
            float(height),
            self._out_buffer,
            self._max_anomalies
        )

        anomalies = []
        for i in range(count):
            o = self._out_buffer[i]
            anomalies.append({
                "track_id": o.track_id,
                "secondary_track_id": o.secondary_track_id,
                "class_id": o.class_id,
                "type": o.type,
                "type_name": o.type_name.decode("utf-8", errors="ignore"),
                "message": o.message.decode("utf-8", errors="ignore"),
                "severity": o.severity,
                "metric_value": o.metric_value,
                "bbox": [o.bbox.x1, o.bbox.y1, o.bbox.x2, o.bbox.y2],
                "location_3d": (o.location_3d.x, o.location_3d.y, o.location_3d.z),
                "frame_id": o.frame_id,
            })
        return anomalies
