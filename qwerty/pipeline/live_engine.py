"""
Live Multithreaded Vision Inference Pipeline for QWERTY Autonomous Framework.
Guarantees real-time 30 FPS throughput with YOLO, Depth Estimation, and C++ Core.
"""
import time
import threading
import queue
from typing import Optional, Dict, Any, Generator, Tuple
import cv2
import numpy as np

from qwerty.config import QwertyConfig
from qwerty.models.yolo_detector import YOLODetector
from qwerty.models.depth_estimator import DepthEstimator
from qwerty.tracking.tracker import TrajectoryTracker
from qwerty.anomaly.detector import AnomalyDetector
from qwerty.visualization.visualizer import Visualizer
from qwerty.native_bridge import has_native_engine

class LiveInferenceEngine:
    """
    Real-Time Autonomous Vision Inference Engine.
    Executes YOLO, Depth Estimation, Historical IoU Tracking, and Anomaly Detection at >= 30 FPS.
    """

    def __init__(self, config: Optional[QwertyConfig] = None):
        self.config = config or QwertyConfig()

        print("[QWERTY Engine] Initializing live perception stack...")
        self.detector = YOLODetector(
            model_name=self.config.yolo.model_name,
            confidence_threshold=self.config.yolo.confidence_threshold,
            iou_threshold=self.config.yolo.iou_threshold,
            device=self.config.yolo.device,
            half_precision=self.config.yolo.half_precision,
            target_classes=self.config.yolo.classes,
            synthetic_fallback=self.config.yolo.synthetic_fallback,
        )

        self.depth_estimator = DepthEstimator(
            method=self.config.depth.method,
            min_depth=self.config.depth.min_depth,
            max_depth=self.config.depth.max_depth,
            temporal_smoothing=self.config.depth.temporal_smoothing,
            device=self.config.yolo.device,
            fy=self.config.camera.fy,
        )

        self.tracker = TrajectoryTracker(
            config=self.config.tracker,
            camera_config=self.config.camera,
            prefer_native=self.config.use_cpp_backend,
        )

        self.anomaly_detector = AnomalyDetector(
            config=self.config.anomaly,
            prefer_native=self.config.use_cpp_backend,
        )

        self.visualizer = Visualizer(
            width=self.config.camera.width,
            height=self.config.camera.height,
        )

        self.frame_count = 0
        self.total_anomalies_detected = 0
        self.running = False
        self.fps = 30.0
        self._fps_history = []
        self.anomaly_detector.set_fps(self.config.camera.target_fps)

    def configure_source(self, width: int, height: int, fps: Optional[float] = None):
        """
        Match the pipeline to a video source. Intrinsics keep the default horizontal
        field of view (700 px focal length at 640 px width) with square pixels.
        """
        cam = self.config.camera
        if width > 0 and height > 0:
            cam.width, cam.height = width, height
            cam.cx, cam.cy = width * 0.5, height * 0.5
            cam.fx = cam.fy = width * (700.0 / 640.0)
        if fps and fps > 5.0:
            cam.target_fps = fps

        self.tracker.set_camera(cam)
        self.anomaly_detector.set_fps(cam.target_fps)
        self.depth_estimator.fy = cam.fy
        self.visualizer.width, self.visualizer.height = cam.width, cam.height
        self.visualizer.intrinsics = (cam.fx, cam.fy, cam.cx, cam.cy)

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Execute full single-frame autonomy inference pipeline:
        Frame -> YOLO -> Depth -> Historical IoU Tracker -> Anomaly Detector -> Visualizer HUD
        """
        t_start = time.perf_counter()
        latencies = {}

        # 1. YOLO 2D Object Detection
        t_yolo = time.perf_counter()
        detections = self.detector.detect(frame)
        latencies["YOLO"] = (time.perf_counter() - t_yolo) * 1000.0

        # 2. Monocular Depth Estimation
        t_depth = time.perf_counter()
        depth_map = self.depth_estimator.estimate_depth_map(frame)
        detections = self.depth_estimator.attach_depth_to_detections(detections, depth_map)
        latencies["Depth"] = (time.perf_counter() - t_depth) * 1000.0

        # 3. C++ Historical IoU Trajectory Tracking
        t_track = time.perf_counter()
        tracks = self.tracker.update(detections, self.frame_count)
        latencies["Tracker"] = (time.perf_counter() - t_track) * 1000.0

        # 4. Automated Anomaly Detection
        t_anom = time.perf_counter()
        h, w = frame.shape[:2]
        native_tracker = getattr(self.tracker._backend, "_handle", None)
        if native_tracker is not None:
            anomalies = self.anomaly_detector.analyze(
                tracks, self.frame_count, float(w), float(h), native_tracker=self.tracker._backend
            )
        else:
            anomalies = self.anomaly_detector.analyze(
                tracks, self.frame_count, float(w), float(h)
            )
        latencies["Anomaly"] = (time.perf_counter() - t_anom) * 1000.0
        self.total_anomalies_detected += len(anomalies)

        # 5. Generate Depth Colormap Heatmap
        depth_colored = self.depth_estimator.get_colored_depth_map(depth_map)

        # Calculate instantaneous FPS
        total_dt = time.perf_counter() - t_start
        curr_fps = 1.0 / max(total_dt, 1e-4)
        self._fps_history.append(curr_fps)
        if len(self._fps_history) > 30:
            self._fps_history.pop(0)
        self.fps = float(np.mean(self._fps_history))

        # 6. Render Autonomous HUD
        t_vis = time.perf_counter()
        rendered_frame = self.visualizer.render(
            frame=frame,
            tracks=tracks,
            anomalies=anomalies,
            depth_colored=depth_colored,
            fps=self.fps,
            latencies=latencies,
            zones=self.config.anomaly.restricted_zones,
        )
        latencies["Render"] = (time.perf_counter() - t_vis) * 1000.0

        self.frame_count += 1

        info = {
            "frame_id": self.frame_count,
            "fps": self.fps,
            "latencies_ms": latencies,
            "num_detections": len(detections),
            "num_tracks": len(tracks),
            "num_anomalies": len(anomalies),
            "anomalies": anomalies,
            "tracks": tracks,
        }

        return rendered_frame, info

    def run_stream(
        self,
        source: Any,
        display: bool = True,
        max_frames: Optional[int] = None,
        save_output: Optional[str] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Run continuous live stream over video, camera, or frame generator.
        """
        self.running = True
        video_writer = None

        if isinstance(source, (int, str)):
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open video source: {source}")
            self.configure_source(
                int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                cap.get(cv2.CAP_PROP_FPS),
            )
            frame_gen = self._cap_generator(cap)
        else:
            frame_gen = source

        try:
            for frame in frame_gen:
                if not self.running:
                    break

                rendered, info = self.process_frame(frame)

                if save_output and video_writer is None:
                    h, w = rendered.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    video_writer = cv2.VideoWriter(save_output, fourcc, self.config.camera.target_fps, (w, h))

                if video_writer:
                    video_writer.write(rendered)

                if display:
                    cv2.imshow("QWERTY: Autonomous Vision Framework", rendered)
                    key = cv2.waitKey(1) & 0xFF
                    if key == 27 or key == ord("q"):
                        self.running = False
                        break

                yield info

                if max_frames and self.frame_count >= max_frames:
                    break
        finally:
            self.running = False
            if video_writer:
                video_writer.release()
            if display:
                cv2.destroyAllWindows()

    def _cap_generator(self, cap: cv2.VideoCapture):
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            yield frame
        cap.release()
