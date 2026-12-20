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


def test_yolo_world_car_recall_against_yolov8n(video, tmp_path):
    """Detector-level car recall with the vehicle vocabulary a collision query compiles to, at the
    tracker's input threshold; 300 processed frames, IoU >= 0.5, boxes >= 40 px tall."""
    import torch
    from ultralytics import YOLO

    from qwerty.compiler import VEHICLES
    from qwerty.models.open_vocab_detector import OpenVocabDetector

    conf = SearchConfig().fast.track_conf
    ref_model = YOLO("yolov8n.pt")
    det = OpenVocabDetector("yolov8s-world.pt", VEHICLES, "cuda" if torch.cuda.is_available() else "cpu", 640,
                            report_conf=conf, cache_dir=tmp_path)
    preds, refs = [], []
    for _, _, frame in _frames(video):
        refs.append(ref_model(frame, classes=[2], conf=0.25, verbose=False)[0].boxes.xyxy.cpu().numpy().tolist())
        preds.append([d["bbox"] for d in det.detect(frame) if d["score"] >= conf])
    recall = detector_recall(preds, refs)
    print(f"\nYOLO-World car recall {recall:.3f} against YOLOv8n ({len(refs)} frames, conf >= {conf})")
    assert recall >= 0.90


def _car_tracks(video, tmp_path, stitch):
    cfg = SearchConfig()
    cfg.out_dir = str(tmp_path)
    perception = Perception(cfg, ["car", "truck", "bus", "motorcycle"])
    if stitch:
        perception.stitcher = IdStitcher()
    perception.configure(1920, 1080, 29.97)
    out = []
    for i, t, frame in _frames(video):
        out.append([(s["id"], s["bbox"]) for s in perception.step(TimedFrame(frame, t, i))
                    if s["class_name"] == "car" and s["status"] == 1 and s["time_since_update"] == 0])
    return out


def test_id_switches_with_and_without_stitcher(video, tmp_path):
    """ID switches, reported only: the YOLOv8n reference fragments this clip itself, so the count is not held to a
    threshold here. The stitcher must not add switches."""
    from ultralytics import YOLO

    from scripts.evaluate import id_switches

    ref_model = YOLO("yolov8n.pt")
    refs = []
    for _, _, frame in _frames(video):
        boxes = ref_model.track(frame, persist=True, classes=[2], conf=0.25, verbose=False)[0].boxes
        ids = boxes.id.int().tolist() if boxes.id is not None else []
        refs.append(list(zip(ids, boxes.xyxy.cpu().numpy().tolist())))
    result = {}
    for stitch in (False, True):
        tracks = _car_tracks(video, tmp_path, stitch)
        n = len({tid for frame in tracks for tid, _ in frame})
        result[stitch] = (id_switches(tracks, refs), n)
    (without, n0), (with_, n1) = result[False], result[True]
    print(f"\nID switches: {with_} with the stitcher ({n1} car tracks, {100 * with_ / max(n1, 1):.1f} per 100), "
          f"{without} without ({n0} tracks)")
    assert with_ <= without


@pytest.mark.parametrize("tracker", ["bytetrack", "historical_iou"])
def test_synthetic_collision_scores_perfectly(tmp_path, tracker):
    """The synthetic clip scores perfectly on both perception paths. Its cars are flat drawings that
    neither YOLO-World nor YOLOv8n detects, so the colour-blob fallback stands in for the detector."""
    import json

    from scripts.evaluate import evaluate, load_incidents
    from scripts.make_eval_clips import make_synthetic_collision

    clip, gt = make_synthetic_collision(tmp_path / "eval")
    cfg = SearchConfig()
    cfg.out_dir = str(tmp_path / "runs")
    cfg.vlm.local_only = True
    cfg.fast.tracker = tracker
    cfg.base.yolo.synthetic_fallback = True
    res = run_search(SearchRequest(video=str(clip), prompt="car collision"), cfg)
    score = evaluate(json.loads(gt.read_text(encoding="utf-8")), load_incidents(res.run_dir))
    print(f"\nsynthetic clip, {tracker}:", score)
    assert score["f1"] == 1.0 and score["mean_start_error_sec"] <= 0.5
