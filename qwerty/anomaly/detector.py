"""
Anomaly Detection Module for QWERTY Autonomous Vision Framework.
Performs automated multi-factor anomaly detection over 3D trajectories and kinematic states.
"""
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from qwerty.config import AnomalyConfig
from qwerty.native_bridge import NativeAnomalyDetector, NativeTracker, has_native_engine

ANOMALY_NAMES = {
    0: "NONE",
    1: "SUDDEN_BRAKING",
    2: "ERRATIC_SWERVE",
    3: "ZONE_INTRUSION",
    4: "CRITICAL_TTC_HAZARD",
    5: "STATIONARY_HAZARD",
}

class AnomalyDetector:
    """
    Automated Anomaly Detector for Autonomous Perception.
    Integrates C++ native engine for ultra-low latency real-time alerts.
    """

    def __init__(self, config: Optional[AnomalyConfig] = None, prefer_native: bool = True):
        self.config = config or AnomalyConfig()
        self.is_native = prefer_native and has_native_engine()
        self.total_alerts_generated = 0
        self.suppressed_false_alarms = 0

        if self.is_native:
            self._backend = NativeAnomalyDetector(self.config)
            print("[QWERTY Anomaly] Initialized with C++ Native Anomaly Engine.")
        else:
            self._backend = None
            print("[QWERTY Anomaly] Initialized with Python Anomaly Engine.")

    def set_fps(self, fps: float):
        if self._backend:
            self._backend.set_fps(fps)

    def add_restricted_zone(self, name: str, polygon_points: List[Tuple[float, float]]):
        """Add normalized [0, 1] 2D geofenced zone boundary."""
        if self._backend:
            self._backend.add_zone(name, polygon_points, True)
        self.config.restricted_zones.append((name, polygon_points))

    def analyze(
        self,
        tracks: List[Dict[str, Any]],
        frame_id: int,
        width: float,
        height: float,
        native_tracker: Optional[NativeTracker] = None,
    ) -> List[Dict[str, Any]]:
        """
        Analyze current frame tracks for anomalies.
        Returns list of anomaly events.
        """
        if self.is_native and native_tracker is not None:
            anomalies = self._backend.analyze(native_tracker, frame_id, width, height)
            self.total_alerts_generated += len(anomalies)
            return anomalies

        return self._analyze_python(tracks, frame_id, width, height)

    def _analyze_python(
        self, tracks: List[Dict[str, Any]], frame_id: int, width: float, height: float
    ) -> List[Dict[str, Any]]:
        anomalies = []

        for track in tracks:
            # Historical IoU stability gating: suppress noise from tentative or jittery tracks
            stability = track.get("stability_score", 1.0)
            status = track.get("status", 1)
            if status != 1 or stability < self.config.min_stability_to_alert:
                self.suppressed_false_alarms += 1
                continue

            pos = track.get("pos_3d", (0.0, 0.0, 10.0))
            vel = track.get("velocity_3d", (0.0, 0.0, 0.0))
            acc = track.get("acceleration_3d", (0.0, 0.0, 0.0))
            box = track.get("bbox", [0, 0, 0, 0])
            speed_3d = float(np.linalg.norm(vel))

            # 1. Critical Time-To-Collision (TTC) Hazard
            if vel[2] < -0.8 and pos[2] > 0.5:
                ttc = pos[2] / (-vel[2])
                if ttc < self.config.critical_ttc_seconds:
                    anomalies.append({
                        "track_id": track["id"],
                        "class_id": track.get("class_id", 0),
                        "type": 4,
                        "type_name": "CRITICAL_TTC_HAZARD",
                        "severity": float(np.clip(1.0 - (ttc / self.config.critical_ttc_seconds), 0.5, 1.0)),
                        "metric_value": float(ttc),
                        "message": f"Critical TTC: {ttc:.2f}s at range {pos[2]:.1f}m (closure: {abs(vel[2]):.1f} m/s)",
                        "bbox": box,
                        "location_3d": pos,
                        "frame_id": frame_id,
                    })

            # 2. Sudden Braking / Severe Deceleration
            if len(track.get("history", [])) >= 5 and speed_3d > 1.2:
                v_dot_a = vel[0] * acc[0] + vel[1] * acc[1] + vel[2] * acc[2]
                decel = -v_dot_a / speed_3d
                if decel > self.config.max_braking_deceleration:
                    anomalies.append({
                        "track_id": track["id"],
                        "class_id": track.get("class_id", 0),
                        "type": 1,
                        "type_name": "SUDDEN_BRAKING",
                        "severity": float(np.clip(decel / (self.config.max_braking_deceleration * 2.0), 0.4, 1.0)),
                        "metric_value": float(decel),
                        "message": f"Severe Deceleration: {decel:.2f} m/s^2 at range {pos[2]:.1f}m",
                        "bbox": box,
                        "location_3d": pos,
                        "frame_id": frame_id,
                    })

            # 3. Erratic Swerving / Heading Deviation
            history = track.get("history", [])
            if len(history) >= 10 and speed_3d > self.config.min_swerve_speed:
                # Historical baseline corridor heading: vector from frame -9 to frame -3
                base_dx = history[3][0] - history[9][0]
                base_dz = history[3][2] - history[9][2]
                curr_dx = vel[0]
                curr_dz = vel[2]

                base_mag = np.hypot(base_dx, base_dz)
                curr_mag = np.hypot(curr_dx, curr_dz)

                if base_mag > 0.5 and curr_mag > 0.5:
                    cos_theta = (base_dx * curr_dx + base_dz * curr_dz) / (base_mag * curr_mag)
                    angle_deg = float(np.degrees(np.arccos(np.clip(cos_theta, -1.0, 1.0))))
                    if angle_deg > self.config.max_swerve_angle_deg:
                        anomalies.append({
                            "track_id": track["id"],
                            "class_id": track.get("class_id", 0),
                            "type": 2,
                            "type_name": "ERRATIC_SWERVE",
                            "severity": float(np.clip(angle_deg / 90.0, 0.4, 1.0)),
                            "metric_value": float(angle_deg),
                            "message": f"Erratic Swerve: {angle_deg:.1f} deg heading change at {speed_3d:.1f} m/s",
                            "bbox": box,
                            "location_3d": pos,
                            "frame_id": frame_id,
                        })

            # 4. Restricted Zone Intrusion
            if width > 0 and height > 0:
                cx_norm = (box[0] + box[2]) * 0.5 / width
                foot_y_norm = box[3] / height
                for zname, zpts in self.config.restricted_zones:
                    if self._point_in_polygon(cx_norm, foot_y_norm, zpts):
                        anomalies.append({
                            "track_id": track["id"],
                            "class_id": track.get("class_id", 0),
                            "type": 3,
                            "type_name": "ZONE_INTRUSION",
                            "severity": 0.85,
                            "metric_value": float(pos[2]),
                            "message": f"Restricted Zone Intrusion: [{zname}] at range {pos[2]:.1f}m",
                            "bbox": box,
                            "location_3d": pos,
                            "frame_id": frame_id,
                        })
                        break

            # 5. Stationary Hazard
            if track.get("age", 0) > self.config.stationary_frame_threshold and speed_3d < self.config.stationary_speed_thresh:
                if len(history) >= 10:
                    anomalies.append({
                        "track_id": track["id"],
                        "class_id": track.get("class_id", 0),
                        "type": 5,
                        "type_name": "STATIONARY_HAZARD",
                        "severity": 0.70,
                        "metric_value": float(track.get("age", 0)),
                        "message": f"Stationary Obstacle in pathway for {track.get('age', 0)} frames at {pos[2]:.1f}m",
                        "bbox": box,
                        "location_3d": pos,
                        "frame_id": frame_id,
                    })

        self.total_alerts_generated += len(anomalies)
        return anomalies

    @staticmethod
    def _point_in_polygon(px: float, py: float, poly: List[Tuple[float, float]]) -> bool:
        if len(poly) < 3:
            return False
        inside = False
        j = len(poly) - 1
        for i in range(len(poly)):
            xi, yi = poly[i]
            xj, yj = poly[j]
            if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi + 1e-7) + xi):
                inside = not inside
            j = i
        return inside
