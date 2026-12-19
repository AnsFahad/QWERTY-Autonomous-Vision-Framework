"""
Depth Estimation Module for QWERTY Autonomous Vision Framework.
Provides real-time metric depth estimation and 2D->3D spatial reconstruction.
"""
import time
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import cv2

class DepthEstimator:
    """
    Monocular Depth Estimator for Autonomy.
    Outputs dense depth maps and per-object metric depth estimates (meters).
    """

    def __init__(
        self,
        method: str = "fast_monocular",
        min_depth: float = 0.5,
        max_depth: float = 60.0,
        temporal_smoothing: float = 0.75,
        device: str = "cuda",
        fy: float = 700.0,
    ):
        self.method = method
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.temporal_smoothing = temporal_smoothing
        self.device = device
        self.fy = fy
        self.prev_depth_map: Optional[np.ndarray] = None
        self.last_latency_ms: float = 0.0

        self.midas_model = None
        self.midas_transform = None
        if self.method == "midas":
            self._init_midas()

    def _init_midas(self):
        try:
            import torch
            print("[QWERTY Depth] Loading MiDaS depth model...")
            self.midas_model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", pretrained=True)
            self.midas_model.to(self.device)
            self.midas_model.eval()
            midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
            self.midas_transform = midas_transforms.small_transform
            print("[QWERTY Depth] MiDaS model loaded successfully.")
        except Exception as e:
            print(f"[QWERTY Depth] MiDaS not loaded ({e}). Using fast monocular perspective engine.")
            self.method = "fast_monocular"

    def estimate_depth_map(self, frame: np.ndarray) -> np.ndarray:
        """
        Estimate dense metric depth map for the input frame.
        Returns float32 ndarray of depth values in meters [H, W].
        """
        t0 = time.perf_counter()
        h, w = frame.shape[:2]

        if self.method == "midas" and self.midas_model is not None:
            depth_map = self._infer_midas(frame)
        else:
            depth_map = self._infer_fast_monocular(frame)

        # Temporal smoothing to reduce frame-to-frame depth jitter
        if self.prev_depth_map is not None and self.prev_depth_map.shape == depth_map.shape:
            depth_map = (
                self.temporal_smoothing * self.prev_depth_map
                + (1.0 - self.temporal_smoothing) * depth_map
            )
        self.prev_depth_map = depth_map.copy()

        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
        return depth_map

    def _infer_fast_monocular(self, frame: np.ndarray) -> np.ndarray:
        """
        High-throughput monocular depth estimation (< 2 ms) for autonomy.
        Combines ground plane perspective projection with image gradient geometry.
        """
        h, w = frame.shape[:2]
        # Autonomous vehicle camera setup: horizon line around 42-45% of frame height
        horizon_y = h * 0.42

        # Vertical coordinate grid
        y_coords = np.linspace(0, h - 1, h, dtype=np.float32)[:, np.newaxis]
        y_grid = np.repeat(y_coords, w, axis=1)

        # Ground plane perspective: depth is inversely proportional to distance from horizon
        # For road points (y > horizon_y), Z ~ camera_height * fy / (y - horizon_y)
        delta_y = np.maximum(y_grid - horizon_y, 1.0)
        camera_height = 1.35  # meters
        depth_ground = (camera_height * self.fy) / delta_y

        # Sky / above horizon gets maximum depth
        depth_map = np.where(y_grid < horizon_y, self.max_depth, depth_ground)

        # Add image structure modulation (contrast & edges give depth cues)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Downscale for fast gradient
        small_gray = cv2.resize(gray, (w // 4, h // 4))
        laplacian = cv2.Laplacian(small_gray, cv2.CV_32F)
        laplacian = cv2.resize(laplacian, (w, h))
        depth_modulation = 1.0 - 0.05 * np.clip(np.abs(laplacian) / 30.0, 0.0, 1.0)
        depth_map = depth_map * depth_modulation

        depth_map = np.clip(depth_map, self.min_depth, self.max_depth)
        return depth_map.astype(np.float32)

    def _infer_midas(self, frame: np.ndarray) -> np.ndarray:
        import torch
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        input_batch = self.midas_transform(rgb).to(self.device)

        with torch.no_grad():
            prediction = self.midas_model(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=frame.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()
            depth_rel = prediction.cpu().numpy()

        # Invert relative disparity to metric depth approximation
        depth_rel = np.maximum(depth_rel, 1e-4)
        depth_metric = 1000.0 / (depth_rel + 10.0)
        return np.clip(depth_metric, self.min_depth, self.max_depth).astype(np.float32)

    def attach_depth_to_detections(
        self, detections: List[Dict[str, Any]], depth_map: np.ndarray
    ) -> List[Dict[str, Any]]:
        """
        Sample metric depth for each 2D bounding box from the depth map.
        Uses bottom-center region (ground contact point of vehicles/pedestrians).
        """
        h, w = depth_map.shape[:2]
        for det in detections:
            box = det["bbox"]
            x1 = int(np.clip(box[0], 0, w - 1))
            y1 = int(np.clip(box[1], 0, h - 1))
            x2 = int(np.clip(box[2], 0, w - 1))
            y2 = int(np.clip(box[3], 0, h - 1))

            if x2 > x1 and y2 > y1:
                # Sample ground contact zone: bottom 25% of bbox, central 50% width
                sample_y1 = int(y1 + 0.75 * (y2 - y1))
                sample_y2 = y2
                sample_x1 = int(x1 + 0.25 * (x2 - x1))
                sample_x2 = int(x1 + 0.75 * (x2 - x1))

                patch = depth_map[sample_y1:sample_y2, sample_x1:sample_x2]
                if patch.size > 0:
                    med_depth = float(np.median(patch))
                else:
                    med_depth = float(depth_map[(y1 + y2) // 2, (x1 + x2) // 2])
            else:
                med_depth = 15.0

            det["depth"] = float(np.clip(med_depth, self.min_depth, self.max_depth))

        return detections

    def get_colored_depth_map(self, depth_map: np.ndarray) -> np.ndarray:
        """Render depth map as an autonomous HUD colormap (INFERNO/TURBO)."""
        norm_depth = (depth_map - self.min_depth) / (self.max_depth - self.min_depth + 1e-5)
        norm_depth = np.clip(norm_depth, 0.0, 1.0)
        depth_u8 = (norm_depth * 255).astype(np.uint8)
        # Invert so close objects are warm/bright, far are dark
        depth_u8 = 255 - depth_u8
        colored = cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO)
        return colored
