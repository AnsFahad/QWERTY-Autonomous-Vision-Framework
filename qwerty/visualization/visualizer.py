"""
Autonomous Vision Visualizer and HUD Overlay for QWERTY Framework.
Renders 3D bounding boxes, depth maps, historical trajectory trails, and anomaly alerts.
"""
from typing import List, Dict, Any, Tuple, Optional
import cv2
import numpy as np

# Autonomous HUD color palette (BGR)
COLOR_NORMAL = (0, 230, 115)       # Emerald Green
COLOR_COASTING = (0, 165, 255)     # Amber
COLOR_WARNING = (0, 140, 255)      # Orange
COLOR_CRITICAL = (40, 40, 255)     # Crimson Red
COLOR_ZONE = (255, 120, 0)         # Cyan/Blue
COLOR_TEXT = (255, 255, 255)
COLOR_PANEL = (20, 24, 28)

CLASS_COLORS = {
    0: (255, 180, 50),   # Person: Cyan/Teal
    1: (180, 220, 50),   # Bicycle: Light Green
    2: (0, 215, 255),    # Car: Bright Gold
    3: (255, 100, 100),  # Motorcycle: Sky Blue
    5: (100, 220, 255),  # Bus: Yellow
    7: (200, 100, 255),  # Truck: Magenta
}

class Visualizer:
    """Professional Autonomy Live HUD Overlay."""

    def __init__(self, width: int = 640, height: int = 480):
        self.width = width
        self.height = height
        self.alert_pulse = 0.0
        self.intrinsics = None  # (fx, fy, cx, cy); defaults to a centred 700 px camera

    def render(
        self,
        frame: np.ndarray,
        tracks: List[Dict[str, Any]],
        anomalies: List[Dict[str, Any]],
        depth_colored: Optional[np.ndarray] = None,
        fps: float = 30.0,
        latencies: Optional[Dict[str, float]] = None,
        zones: Optional[List[Tuple[str, List[Tuple[float, float]]]]] = None,
    ) -> np.ndarray:
        """Render complete HUD overlay onto frame."""
        vis = frame.copy()
        h, w = vis.shape[:2]
        self.alert_pulse = (self.alert_pulse + 0.15) % (2.0 * np.pi)

        # 1. Draw Restricted Safety Zones
        if zones:
            self._draw_zones(vis, zones)

        # 2. Build quick lookup for anomalous tracks
        anomaly_map = {a["track_id"]: a for a in anomalies}

        # 3. Draw Tracked Objects & Historical Trajectory Trails
        for t in tracks:
            self._draw_track(vis, t, anomaly_map.get(t["id"]))

        # 4. Draw Picture-in-Picture Depth Heatmap
        if depth_colored is not None:
            self._draw_depth_pip(vis, depth_colored)

        # 5. Draw Live Telemetry HUD Bar
        self._draw_telemetry_bar(vis, fps, latencies, len(tracks), len(anomalies))

        # 6. Draw Anomaly Warning Banners
        if anomalies:
            self._draw_anomaly_banners(vis, anomalies)

        return vis

    def _draw_zones(self, img: np.ndarray, zones: List[Tuple[str, List[Tuple[float, float]]]]):
        h, w = img.shape[:2]
        overlay = img.copy()

        for name, pts in zones:
            pixel_pts = np.array([[int(x * w), int(y * h)] for x, y in pts], dtype=np.int32)
            cv2.fillPoly(overlay, [pixel_pts], (40, 60, 120))
            cv2.polylines(img, [pixel_pts], True, (0, 165, 255), 2, cv2.LINE_AA)

            # Zone label
            if len(pixel_pts) > 0:
                lx, ly = pixel_pts[0]
                cv2.putText(img, f"ZONE: {name}", (lx + 5, ly - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1, cv2.LINE_AA)

        cv2.addWeighted(overlay, 0.25, img, 0.75, 0, img)

    def _draw_track(self, img: np.ndarray, track: Dict[str, Any], anomaly: Optional[Dict[str, Any]]):
        h, w = img.shape[:2]
        box = track["bbox"]
        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        tid = track["id"]
        cid = track.get("class_id", 0)
        pos = track.get("pos_3d", (0.0, 0.0, 10.0))
        vel = track.get("velocity_3d", (0.0, 0.0, 0.0))
        speed_kmh = np.linalg.norm(vel) * 3.6
        stability = track.get("stability_score", 1.0)
        status = track.get("status", 1)

        # Determine bounding box color
        if anomaly is not None:
            # Pulsing red/crimson for anomalies
            pulse_val = int(180 + 75 * np.sin(self.alert_pulse))
            box_color = (30, 30, pulse_val)
            thickness = 3
        elif status == 2:  # Coasting
            box_color = COLOR_COASTING
            thickness = 1
        else:
            box_color = CLASS_COLORS.get(cid, COLOR_NORMAL)
            thickness = 2

        # Draw Corner Bracket Bounding Box
        self._draw_tech_brackets(img, x1, y1, x2, y2, box_color, thickness)

        # Draw Trajectory Breadcrumb Trail
        history = track.get("history", [])
        if len(history) > 1:
            cam_fx, cam_fy, cam_cx, cam_cy = self.intrinsics or (700.0, 700.0, w * 0.5, h * 0.5)
            for k in range(len(history) - 1):
                p1 = history[k]
                p2 = history[k + 1]
                if p1[2] > 0.1 and p2[2] > 0.1:
                    u1 = int((p1[0] * cam_fx / p1[2]) + cam_cx)
                    v1 = int((p1[1] * cam_fy / p1[2]) + cam_cy)
                    u2 = int((p2[0] * cam_fx / p2[2]) + cam_cx)
                    v2 = int((p2[1] * cam_fy / p2[2]) + cam_cy)

                    if 0 <= u1 < w and 0 <= v1 < h and 0 <= u2 < w and 0 <= v2 < h:
                        alpha = max(0.2, 1.0 - (k / len(history)))
                        trail_color = (
                            int(box_color[0] * alpha),
                            int(box_color[1] * alpha),
                            int(box_color[2] * alpha),
                        )
                        cv2.line(img, (u1, v1), (u2, v2), trail_color, max(1, int(3 * alpha)), cv2.LINE_AA)

        # Draw HUD Tag Above Bounding Box
        label_text = f"ID:{tid} Z={pos[2]:.1f}m {speed_kmh:.0f}km/h"
        if anomaly:
            label_text = f"ALERT: {anomaly['type_name']}! {label_text}"

        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        tag_y1 = max(0, y1 - th - 8)
        tag_y2 = y1

        cv2.rectangle(img, (x1, tag_y1), (x1 + tw + 10, tag_y2), (20, 20, 25), -1)
        cv2.rectangle(img, (x1, tag_y1), (x1 + tw + 10, tag_y2), box_color, 1)
        cv2.putText(img, label_text, (x1 + 5, tag_y2 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_TEXT, 1, cv2.LINE_AA)

        # Stability Indicator Bar
        bar_w = 40
        bar_h = 4
        bar_x = x1
        bar_y = y2 + 4
        fill_w = int(bar_w * np.clip(stability, 0.0, 1.0))
        cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
        cv2.rectangle(img, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), (0, 230, 115), -1)

    def _draw_tech_brackets(self, img: np.ndarray, x1: int, y1: int, x2: int, y2: int, color: Tuple[int, int, int], thickness: int):
        # Draw tech corner brackets instead of plain rectangle
        corner_len = min(16, (x2 - x1) // 3, (y2 - y1) // 3)
        if corner_len <= 2:
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
            return

        # Top-left
        cv2.line(img, (x1, y1), (x1 + corner_len, y1), color, thickness)
        cv2.line(img, (x1, y1), (x1, y1 + corner_len), color, thickness)
        # Top-right
        cv2.line(img, (x2, y1), (x2 - corner_len, y1), color, thickness)
        cv2.line(img, (x2, y1), (x2, y1 + corner_len), color, thickness)
        # Bottom-left
        cv2.line(img, (x1, y2), (x1 + corner_len, y2), color, thickness)
        cv2.line(img, (x1, y2), (x1, y2 - corner_len), color, thickness)
        # Bottom-right
        cv2.line(img, (x2, y2), (x2 - corner_len, y2), color, thickness)
        cv2.line(img, (x2, y2), (x2, y2 - corner_len), color, thickness)

    def _draw_depth_pip(self, img: np.ndarray, depth_colored: np.ndarray):
        """Draw small picture-in-picture depth map in top-right corner."""
        h, w = img.shape[:2]
        pip_w = 160
        pip_h = 120
        pip_x = w - pip_w - 12
        pip_y = 40

        small_depth = cv2.resize(depth_colored, (pip_w, pip_h))
        # Add border
        cv2.rectangle(img, (pip_x - 1, pip_y - 1), (pip_x + pip_w + 1, pip_y + pip_h + 1), (80, 90, 105), 1)
        img[pip_y:pip_y + pip_h, pip_x:pip_x + pip_w] = small_depth
        cv2.putText(img, "DEPTH HEATMAP (Z)", (pip_x + 6, pip_y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)

    def _draw_telemetry_bar(
        self,
        img: np.ndarray,
        fps: float,
        latencies: Optional[Dict[str, float]],
        num_tracks: int,
        num_anomalies: int,
    ):
        w = img.shape[1]
        bar_h = 32

        # Draw translucent top banner
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_h), COLOR_PANEL, -1)
        cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)

        fps_color = (0, 255, 128) if fps >= 28.0 else (0, 165, 255)
        cv2.putText(img, f"QWERTY VISION | {fps:.1f} FPS", (10, 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, fps_color, 2, cv2.LINE_AA)

        # Tracker badge
        cv2.putText(img, "TRACKER: HISTORICAL IoU", (210, 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 220, 255), 1, cv2.LINE_AA)

        # Tracks & anomalies count
        stat_str = f"TRACKS: {num_tracks} | ALERTS: {num_anomalies}"
        cv2.putText(img, stat_str, (w - 360, 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1, cv2.LINE_AA)

        # Latency breakdown at bottom left
        if latencies:
            lat_str = " | ".join([f"{k}: {v:.1f}ms" for k, v in latencies.items()])
            cv2.putText(img, lat_str, (10, img.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 200, 220), 1, cv2.LINE_AA)

    def _draw_anomaly_banners(self, img: np.ndarray, anomalies: List[Dict[str, Any]]):
        h, w = img.shape[:2]
        banner_y = h - 55

        for i, a in enumerate(anomalies[:2]):
            by = banner_y - (i * 32)
            cv2.rectangle(img, (10, by), (w - 10, by + 26), (20, 20, 180), -1)
            cv2.rectangle(img, (10, by), (w - 10, by + 26), (60, 60, 255), 2)

            msg = f"! ANOMALY ALERT [{a['type_name']}] Track #{a['track_id']}: {a['message']}"
            cv2.putText(img, msg, (20, by + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
