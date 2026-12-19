"""Acceptance gates on real video (slow: GPU weights and assets/realtime.mp4).

Tracking gates use the first 600 frames of realtime.mp4 with every second frame processed, against
YOLOv8n reference car boxes at least 40 px tall.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from qwerty.config import SearchConfig
from qwerty.orchestrator import SearchRequest, run_search
from qwerty.perception import Perception
from qwerty.tracking.stitcher import IdStitcher
from qwerty.video_source import TimedFrame
from scripts.evaluate import detector_recall

pytestmark = pytest.mark.slow

VIDEO = Path("assets/realtime.mp4")
FRAMES, STRIDE = 600, 2


@pytest.fixture(scope="module")
def video():
    if not VIDEO.exists():
        pytest.skip("assets/realtime.mp4 not present")
    return VIDEO


def _frames(path, count=FRAMES, stride=STRIDE):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    try:
        for i in range(count):
            ok, frame = cap.read()
            if not ok:
                return
            if i % stride == 0:
                yield i, i / fps, frame
    finally:
        cap.release()


def test_tracked_car_recall_and_track_length(video, tmp_path):
    from ultralytics import YOLO

    ref_model = YOLO("yolov8n.pt")
    cfg = SearchConfig()
    cfg.out_dir = str(tmp_path)
    perception = Perception(cfg, ["person", "car"])
    perception.stitcher = IdStitcher()
    perception.configure(1920, 1080, 29.97)
    tracked, refs, life = [], [], {}
    for i, t, frame in _frames(video):
        refs.append(ref_model(frame, classes=[2], conf=0.25, verbose=False)[0].boxes.xyxy.cpu().numpy().tolist())
        fresh = [s for s in perception.step(TimedFrame(frame, t, i))
                 if s["class_name"] == "car" and s["status"] == 1 and s["time_since_update"] == 0]
        tracked.append([s["bbox"] for s in fresh])
        for s in fresh:
            life[s["id"]] = life.get(s["id"], 0) + 1
    recall = detector_recall(tracked, refs)
    lives = np.array(list(life.values()))
    long_share = lives[lives >= 10].sum() / lives.sum()
    print(f"\ntracked car recall {recall:.2f}; {len(life)} track IDs, median length {np.median(lives):.0f} frames; "
          f"share of boxes on tracks of >= 10 frames {long_share:.2f}")
    assert recall >= 0.50
    assert long_share >= 0.80


def _dark_van(path):
    """Crop of the dark van at frame 120, where it is close to the camera (about 115 x 155 px)."""
    from ultralytics import YOLO

    frame = next(f for i, _, f in _frames(path, 121, 1) if i == 120)
    boxes = YOLO("yolov8n.pt")(frame, classes=[2, 7], conf=0.3, verbose=False)[0].boxes.xyxy.cpu().numpy()
    lane = [b for b in boxes if 850 < (b[0] + b[2]) / 2 < 1050 and b[1] > 250]
    x1, y1, x2, y2 = max(lane, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])).astype(int)
    return frame[y1:y2, x1:x2].copy()


def test_photo_search_finds_the_van_and_nothing_else(video, tmp_path):
    ref = tmp_path / "van.png"
    cv2.imwrite(str(ref), _dark_van(video))
    cfg = SearchConfig()
    cfg.out_dir = str(tmp_path / "runs")
    cfg.vlm.local_only = True
    res = run_search(SearchRequest(video=str(video), ref_image=str(ref), max_frames=300), cfg)
    print("\nincidents:", [(i.verdict.mode, i.track_ids, round(i.start_sec, 2), round(i.end_sec, 2), i.similarity)
                           for i in res.incidents])
    assert len(res.incidents) == 1
    [inc] = res.incidents
    assert inc.verdict.mode == "visual_match"
    assert inc.start_sec <= 2.0 <= inc.end_sec  # frame 120, where the photo was taken
