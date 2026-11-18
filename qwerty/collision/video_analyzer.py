"""
Video Collision Analyzer for QWERTY Framework.
Analyzes any video feed or file to detect and extract exact car-to-car collision timestamps.
"""
import os
import json
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Union, Generator
import cv2
import numpy as np

from qwerty.config import QwertyConfig
from qwerty.pipeline.live_engine import LiveInferenceEngine
from qwerty.collision.collision_detector import CarCollisionDetector, CollisionEvent, format_timestamp

class VideoCollisionAnalyzer:
    """
    Dedicated video feed collision analyzer.
    Extracts timestamps where collisions occur between two cars.
    """

    def __init__(self, config: Optional[QwertyConfig] = None, fps: Optional[float] = None):
        self.config = config or QwertyConfig()
        self.fps = fps or float(self.config.camera.target_fps)

        self.engine = LiveInferenceEngine(self.config)
        self.collision_detector = CarCollisionDetector(fps=self.fps)
        self.detected_events: List[CollisionEvent] = []

    def analyze(
        self,
        video_source: Union[str, int, Generator[np.ndarray, None, None]],
        max_frames: Optional[int] = None,
        save_annotated_video: Optional[str] = None,
        display: bool = False,
        progress_callback: Optional[callable] = None,
    ) -> List[CollisionEvent]:
        """
        Process video feed and return all car collision timestamp events.

        Args:
            video_source: Video file path (.mp4, .avi), webcam index (0), or frame generator.
            max_frames: Optional limit on number of frames to analyze.
            save_annotated_video: Path to save annotated output video.
            display: Whether to show GUI display window during analysis.
            progress_callback: Optional callback(current_frame, total_frames, fps).

        Returns:
            List[CollisionEvent] containing all car collision timestamps and details.
        """
        self.collision_detector.reset()
        video_writer = None
        total_video_frames = None

        if isinstance(video_source, (int, str)):
            cap = cv2.VideoCapture(video_source)
            if not cap.isOpened():
                raise RuntimeError(f"Unable to open video source: {video_source}")
            vid_fps = cap.get(cv2.CAP_PROP_FPS)
            if vid_fps and vid_fps > 5.0:
                self.fps = vid_fps
                self.collision_detector.fps = vid_fps
            vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if vid_w > 0 and vid_h > 0:
                self.config.camera.width = vid_w
                self.config.camera.height = vid_h
                self.config.camera.cx = vid_w * 0.5
                self.config.camera.cy = vid_h * 0.5
                self.config.camera.fx = vid_w * (700.0 / 640.0)
                self.config.camera.fy = vid_h * (700.0 / 480.0)
            total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_gen = self._cap_generator(cap)
        else:
            frame_gen = video_source

        frame_idx = 0
        t_start = time.perf_counter()

        try:
            for frame in frame_gen:
                if frame is None:
                    break

                curr_time_sec = frame_idx / max(1.0, self.fps)

                # Run perception pipeline
                rendered_frame, info = self.engine.process_frame(frame)
                tracks = info.get("tracks", [])

                # Run car-to-car collision detector
                active_events = self.collision_detector.process_frame(
                    tracks=tracks,
                    frame_id=frame_idx,
                    current_time_sec=curr_time_sec,
                )

                # Draw collision annotations on top of frame if needed
                if save_annotated_video or display:
                    annotated = self._render_collision_hud(
                        rendered_frame, active_events, frame_idx, curr_time_sec
                    )

                    if save_annotated_video:
                        if video_writer is None:
                            h, w = annotated.shape[:2]
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            video_writer = cv2.VideoWriter(save_annotated_video, fourcc, self.fps, (w, h))
                        video_writer.write(annotated)

                    if display:
                        cv2.imshow("QWERTY Collision Timestamp Analyzer", annotated)
                        key = cv2.waitKey(1) & 0xFF
                        if key == 27 or key == ord("q"):
                            break

                frame_idx += 1

                if progress_callback and frame_idx % 30 == 0:
                    progress_callback(frame_idx, total_video_frames, self.engine.fps)

                if max_frames and frame_idx >= max_frames:
                    break

        finally:
            if video_writer:
                video_writer.release()
            if display:
                cv2.destroyAllWindows()

        self.detected_events = self.collision_detector.finalize(frame_idx)
        return self.detected_events

    def _render_collision_hud(
        self,
        img: np.ndarray,
        active_events: List[CollisionEvent],
        frame_idx: int,
        curr_time_sec: float,
    ) -> np.ndarray:
        h, w = img.shape[:2]
        vis = img.copy()

        # Timestamp HUD at bottom right
        ts_str = format_timestamp(curr_time_sec)
        cv2.putText(
            vis, f"TIME: {ts_str} (FRAME: {frame_idx})",
            (w - 290, h - 35),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA
        )

        for event in active_events:
            # Draw collision contact envelope
            box = event.bbox_contact
            x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 3)

            # Impact badge
            badge_text = f"! CAR COLLISION #{event.event_id}: Car {event.car_a_id} <-> Car {event.car_b_id} [{event.impact_speed_kmh:.0f} km/h]"
            (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(vis, (x1, max(0, y1 - th - 10)), (x1 + tw + 10, y1), (0, 0, 200), -1)
            cv2.putText(
                vis, badge_text, (x1 + 5, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA
            )

            # Prominent Collision Warning Header Banner
            cv2.rectangle(vis, (0, 32), (w, 75), (0, 0, 180), -1)
            cv2.putText(
                vis,
                f"CRITICAL: CAR COLLISION OCCURRING AT {event.impact_timestamp} (Car #{event.car_a_id} & Car #{event.car_b_id})",
                (20, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA
            )

        return vis

    def _cap_generator(self, cap: cv2.VideoCapture):
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            yield frame
        cap.release()

    def print_timestamp_report(self):
        """Print structured table of all detected collision timestamps."""
        print("\n" + "=" * 90)
        print("                   CAR-TO-CAR COLLISION TIMESTAMP REPORT")
        print("=" * 90)

        if not self.detected_events:
            print("  No car-to-car collisions detected in the provided video feed.")
            print("=" * 90 + "\n")
            return

        header = f"{'Event':<7} | {'Cars Involved':<16} | {'Start Time':<12} | {'Peak Impact':<12} | {'End Time':<12} | {'Duration':<9} | {'Speed':<9}"
        print(header)
        print("-" * 90)

        for ev in self.detected_events:
            cars_str = f"Car #{ev.car_a_id} <-> #{ev.car_b_id}"
            dur_str = f"{ev.end_time_sec - ev.start_time_sec:.2f}s"
            spd_str = f"{ev.impact_speed_kmh:.1f} km/h"
            row = (
                f"#{ev.event_id:<6} | {cars_str:<16} | {ev.start_timestamp:<12} | "
                f"{ev.impact_timestamp:<12} | {ev.end_timestamp:<12} | {dur_str:<9} | {spd_str:<9}"
            )
            print(row)

        print("-" * 90)
        print(f"Total Collisions Detected: {len(self.detected_events)}")
        print("=" * 90 + "\n")

    def save_json(self, output_path: str):
        """Export collision timestamps and metrics to a JSON file."""
        events_data = [ev.to_dict() for ev in self.detected_events]
        payload = {
            "total_collisions": len(events_data),
            "video_fps": self.fps,
            "collision_events": events_data,
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"[QWERTY] Collision timestamps exported to: {output_path}")
