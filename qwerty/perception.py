"""Perception: detector + tracker + depth -> track snapshots.

Snapshots keep the v1 track keys, so v1 consumers (CarCollisionDetector, Visualizer) work
unchanged, and add `class_name` and `box_history` (recent (t_sec, bbox) pairs, newest last).
"""

from __future__ import annotations

import copy
import logging
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from qwerty.config import CameraConfig, SearchConfig
from qwerty.models.depth_estimator import DepthEstimator
from qwerty.tracking.kinematics import update_kinematics
from qwerty.tracking.tracker import TrajectoryTracker
from qwerty.video_source import TimedFrame

log = logging.getLogger(__name__)

HISTORY_LEN = 20
DEFAULT_DEPTH_M = 10.0
FOCAL_PER_PX = 700.0 / 640.0  # v1 intrinsics: 700 px focal length at 640 px width


class Perception:
    def __init__(self, cfg: SearchConfig, classes: list[str], detector: Any = None, depth: Any = None) -> None:
        self.cfg = cfg
        self.classes = list(classes)
        self.cam: CameraConfig = copy.deepcopy(cfg.base.camera)
        self.tracker_cfg = cfg.base.tracker

        if detector is None:
            from qwerty.models.open_vocab_detector import OpenVocabDetector

            f = cfg.fast
            detector = OpenVocabDetector(f.detector_weights, self.classes, cfg.base.yolo.device, f.imgsz,
                                         track_conf=f.track_conf, report_conf=f.report_conf, half=f.half,
                                         cache_dir=Path(cfg.out_dir) / "cache",
                                         synthetic_fallback=cfg.base.yolo.synthetic_fallback,
                                         track_buffer_scale=f.track_buffer_scale)
        self.detector = detector

        self.mode = cfg.fast.tracker
        if self.mode == "bytetrack" and getattr(detector, "model", None) is None:
            log.warning("no detector model (synthetic feed); tracking with historical IoU instead of ByteTrack")
            self.mode = "historical_iou"

        if depth is None and cfg.base.depth.enabled:
            d = cfg.base.depth
            depth = DepthEstimator(method=d.method, min_depth=d.min_depth, max_depth=d.max_depth,
                                   temporal_smoothing=d.temporal_smoothing, device=cfg.base.yolo.device,
                                   fy=self.cam.fy)
        self.depth = depth

        self.tracker = TrajectoryTracker(self.tracker_cfg, self.cam) if self.mode == "historical_iou" else None
        self.stitcher: Any = None  # IdStitcher for ByteTrack IDs; set by the caller
        self._states: dict[int, dict[str, Any]] = {}
        self._boxes: dict[int, deque] = {}
        self._frame_count = 0

    # ---------------------------------------------------------------- set-up

    def configure(self, width: int, height: int, fps: float) -> None:
        """Match intrinsics to the source (as LiveInferenceEngine.configure_source); `fps` is the processed fps."""
        if width > 0 and height > 0:
            self.cam.width, self.cam.height = width, height
            self.cam.cx, self.cam.cy = width * 0.5, height * 0.5
            self.cam.fx = self.cam.fy = width * FOCAL_PER_PX
        if fps and fps > 5.0:
            self.cam.target_fps = fps
        if self.tracker is not None:
            self.tracker.set_camera(self.cam)
        if self.depth is not None:
            self.depth.fy = self.cam.fy

    def reset(self) -> None:
        self._states.clear()
        self._boxes.clear()
        self._frame_count = 0
        if self.stitcher is not None:
            self.stitcher.reset()
        if self.tracker is not None:
            self.tracker.reset()
        self.detector.reset_tracking()

    # ------------------------------------------------------------------ step

    def step(self, tf: TimedFrame) -> list[dict]:
        self._frame_count += 1
        frame = tf.frame
        if self.mode == "bytetrack":
            dets = self.detector.track(frame)
        else:
            dets = self.detector.detect(frame)
        self._attach_depth(frame, dets)

        if self.mode == "bytetrack":
            tracks = self._update_bytetrack(dets, tf)
        else:
            tracks = self.tracker.update(dets, self._frame_count)

        if self.mode == "historical_iou":
            # The v1 trackers hide tentative tracks, so box history starts at confirmation.
            for t in tracks:
                if t["time_since_update"] == 0:
                    self._boxes.setdefault(t["id"], deque()).append((tf.t_sec, list(t["bbox"])))
            keep = {t["id"] for t in tracks}
        else:
            keep = set(self._states)
        for tid in list(self._boxes):
            hist = self._boxes[tid]
            while hist and hist[0][0] < tf.t_sec - self.cfg.fast.box_history_sec:
                hist.popleft()
            if tid not in keep:
                del self._boxes[tid]

        snapshots = []
        for t in tracks:
            hist = self._boxes.get(t["id"], deque())
            snap = dict(t)
            snap["history"] = list(t["history"])
            snap.setdefault("depth", float(t["pos_3d"][2]))
            cid = int(snap["class_id"])
            snap["class_name"] = self.classes[cid] if 0 <= cid < len(self.classes) else f"obj_{cid}"
            snap["box_history"] = list(hist)
            snapshots.append(snap)
        return snapshots

    # --------------------------------------------------------------- helpers

    def _attach_depth(self, frame: np.ndarray, dets: list[dict]) -> None:
        if not dets:
            return
        if self.depth is None:
            for d in dets:
                d.setdefault("depth", DEFAULT_DEPTH_M)
            return
        h, w = frame.shape[:2]
        long_side = self.cfg.fast.depth_long_side
        scale = min(1.0, long_side / max(h, w)) if long_side else 1.0
        small = frame if scale == 1.0 else cv2.resize(frame, (round(w * scale), round(h * scale)),
                                                      interpolation=cv2.INTER_AREA)
        self.depth.fy = self.cam.fy * scale
        depth_map = self.depth.estimate_depth_map(small)
        scaled = [{"bbox": [v * scale for v in d["bbox"]]} for d in dets]
        self.depth.attach_depth_to_detections(scaled, depth_map)
        for d, s in zip(dets, scaled):
            d["depth"] = s["depth"]

    def _unproject(self, u: float, v: float, depth: float) -> tuple[float, float, float]:
        z = max(0.1, depth)
        return ((u - self.cam.cx) * z / self.cam.fx, (v - self.cam.cy) * z / self.cam.fy, z)

    def _stability(self, st: dict[str, Any], coasting: bool) -> float:
        hit_ratio = st["hits"] / max(1, st["age"])
        coast_penalty = max(0.0, 1.0 - st["time_since_update"] * 0.2)
        if coasting:
            return float(np.clip(0.5 * hit_ratio + 0.5 * coast_penalty, 0.0, 1.0))
        jitter_penalty = np.exp(-np.linalg.norm(st["acceleration_3d"]) * 0.05)
        return float(np.clip(0.4 * hit_ratio + 0.3 * coast_penalty + 0.3 * jitter_penalty, 0.0, 1.0))

    def _update_bytetrack(self, dets: list[dict], tf: TimedFrame) -> list[dict]:
        fps = float(self.cam.target_fps) or 30.0
        for st in self._states.values():
            st["age"] += 1
            st["time_since_update"] += 1

        if self.stitcher is not None:
            dets = self.stitcher.map(tf.t_sec, dets)
        seen: set[int] = set()
        for d in dets:
            tid = int(d["track_id"])
            if tid in seen:
                continue
            seen.add(tid)
            box = list(d["bbox"])
            depth = float(d.get("depth", DEFAULT_DEPTH_M))
            pos = self._unproject((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5, depth)
            self._boxes.setdefault(tid, deque()).append((tf.t_sec, list(box)))
            st = self._states.get(tid)
            if st is None:
                st = {
                    # ByteTrack reports a new track only after two consecutive matches: confirmed already.
                    "id": tid, "class_id": int(d["class_id"]), "status": 1,
                    "bbox": box, "score": float(d["score"]), "pos_3d": pos,
                    "velocity_3d": (0.0, 0.0, 0.0), "acceleration_3d": (0.0, 0.0, 0.0),
                    "age": 1, "hits": 1, "hit_streak": 1, "time_since_update": 0, "stability_score": 0.5,
                    "history": deque([pos], maxlen=HISTORY_LEN), "depth": depth,
                }
                self._states[tid] = st
                continue
            frames_elapsed = st["time_since_update"]  # >= 1: frames since the last measurement
            st["bbox"] = box
            st["score"] = float(d["score"])
            st["class_id"] = int(d["class_id"])
            st["depth"] = depth
            update_kinematics(st, pos, frames_elapsed / fps)
            st["hits"] += 1
            st["hit_streak"] += 1
            st["time_since_update"] = 0
            st["status"] = 1
            st["history"].appendleft(pos)
            st["stability_score"] = self._stability(st, coasting=False)

        for tid, st in self._states.items():
            if tid not in seen and st["time_since_update"] > 0:
                st["hit_streak"] = 0
                if st["status"] == 1:
                    st["status"] = 2
                st["stability_score"] = self._stability(st, coasting=True)

        for tid in [t for t, st in self._states.items() if st["time_since_update"] > self.tracker_cfg.max_age]:
            del self._states[tid]

        return [st for st in self._states.values() if st["status"] in (1, 2)]
