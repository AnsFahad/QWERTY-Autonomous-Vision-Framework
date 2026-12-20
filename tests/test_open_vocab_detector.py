"""Open-vocabulary detector: cache key, track filtering, synthetic fallback; GPU checks are `slow`."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from qwerty.models.open_vocab_detector import OpenVocabDetector, vocab_cache_name

ROOT = Path(__file__).resolve().parents[1]
FRAME = np.zeros((480, 640, 3), np.uint8)


class StubBoxes:
    def __init__(self, xyxy, conf, cls, ids):
        self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
        self.conf = torch.tensor(conf, dtype=torch.float32)
        self.cls = torch.tensor(cls, dtype=torch.float32)
        self.id = None if ids is None else torch.tensor(ids, dtype=torch.float32)


class StubModel:
    def __init__(self, boxes: StubBoxes):
        self.boxes = boxes
        self.kwargs: dict = {}

    def track(self, frame, **kwargs):
        raise AssertionError("tracking runs on predict() output")

    def predict(self, frame, **kwargs):
        self.kwargs = kwargs
        return [SimpleNamespace(boxes=self.boxes)]


def make_detector(monkeypatch, boxes=None, classes=("person", "car"), **kw):
    stub = StubModel(boxes or StubBoxes([[0, 0, 10, 10], [5, 5, 50, 50]], [0.15, 0.6], [1, 1], [1, 2]))
    monkeypatch.setattr(OpenVocabDetector, "_load_model", lambda self: stub)
    det = OpenVocabDetector("yolov8s-world.pt", list(classes), "cpu", 640, **kw)
    det.model_stub = stub
    return det


def test_cache_key_changes_with_classes_and_imgsz():
    base = vocab_cache_name("yolov8s-world", ["car"], "abc", 640)
    assert base.startswith("yolov8s-world_") and base.endswith(".pt")
    assert vocab_cache_name("yolov8s-world", ["car"], "abc", 640) == base
    assert vocab_cache_name("yolov8s-world", ["car", "person"], "abc", 640) != base
    assert vocab_cache_name("yolov8s-world", ["car"], "abc", 1280) != base
    assert vocab_cache_name("yolov8s-world", ["car"], "def", 640) != base


def test_track_predicts_at_low_conf_and_tracks(monkeypatch):
    det = make_detector(monkeypatch)
    out = det.track(FRAME)
    kw = det.model_stub.kwargs
    assert kw["conf"] == 0.1 and kw["imgsz"] == 640 and kw["half"] is False and kw["verbose"] is False
    assert [d["score"] for d in out] == [pytest.approx(0.6)]  # a 0.15 box never starts a track
    assert isinstance(out[0]["track_id"], int) and out[0]["class_id"] == 1 and out[0]["class_name"] == "car"
    assert out[0]["bbox"] == [5.0, 5.0, 50.0, 50.0]


def test_track_reports_low_score_continuation(monkeypatch):
    det = make_detector(monkeypatch, boxes=StubBoxes([[5, 5, 50, 50]], [0.6], [1], None))
    [first] = det.track(FRAME)
    det.model_stub.boxes = StubBoxes([[7, 7, 52, 52]], [0.15], [1], None)
    [cont] = det.track(FRAME)
    assert cont["track_id"] == first["track_id"] and cont["score"] == pytest.approx(0.15)
    assert cont["bbox"] == [7.0, 7.0, 52.0, 52.0]


def test_track_follows_fast_motion(monkeypatch):
    det = make_detector(monkeypatch, boxes=StubBoxes([[100, 100, 140, 140]], [0.6], [1], None))
    ids = []
    for i in range(4):
        det.model_stub.boxes = StubBoxes([[100, 100 + 32 * i, 140, 140 + 32 * i]], [0.6], [1], None)
        ids += [d["track_id"] for d in det.track(FRAME)]
    assert len(ids) == 4 and len(set(ids)) == 1


def test_detect_filters_report_conf(monkeypatch):
    det = make_detector(monkeypatch)
    out = det.detect(FRAME)
    assert [d["score"] for d in out] == [pytest.approx(0.6)] and "track_id" not in out[0]
    assert det.model_stub.kwargs["conf"] == 0.25


def test_reset_tracking_restarts_ids(monkeypatch):
    det = make_detector(monkeypatch)
    first = det.track(FRAME)[0]["track_id"]
    det.track(FRAME)
    det.reset_tracking()
    det.model_stub.boxes = StubBoxes([[300, 300, 340, 340]], [0.6], [1], None)
    assert det.track(FRAME)[0]["track_id"] == first


def _red_box_frame():
    frame = np.zeros((240, 320, 3), np.uint8)
    cv2.rectangle(frame, (100, 100), (160, 140), (40, 40, 220), -1)
    return frame


def test_synthetic_fallback_remaps_class(monkeypatch):
    def broken(self):
        raise RuntimeError("no weights")

    monkeypatch.setattr(OpenVocabDetector, "_load_model", broken)
    det = OpenVocabDetector("missing.pt", ["truck", "car"], "cpu", 640, synthetic_fallback=True)
    out = det.detect(_red_box_frame())
    assert len(out) == 1 and out[0]["class_id"] == 1 and out[0]["class_name"] == "car"


def test_synthetic_fallback_used_when_model_sees_nothing(monkeypatch):
    det = make_detector(monkeypatch, boxes=StubBoxes(np.zeros((0, 4)), [], [], None),
                        classes=("car",), synthetic_fallback=True)
    out = det.detect(_red_box_frame())
    assert len(out) == 1 and out[0]["class_id"] == 0


def test_track_uses_synthetic_fallback_when_model_sees_nothing(monkeypatch):
    det = make_detector(monkeypatch, boxes=StubBoxes(np.zeros((0, 4)), [], [], None),
                        classes=("truck", "car"), synthetic_fallback=True)
    out = det.track(_red_box_frame())
    assert len(out) == 1 and out[0]["class_name"] == "car" and out[0]["track_id"] >= 1
    np.testing.assert_allclose(out[0]["bbox"], [100, 100, 160, 140], atol=2)


def test_synthetic_fallback_needs_car_class(monkeypatch):
    with pytest.raises(ValueError):
        make_detector(monkeypatch, classes=("person",), synthetic_fallback=True)


def test_load_failure_without_fallback_raises(monkeypatch):
    def broken(self):
        raise RuntimeError("no weights")

    monkeypatch.setattr(OpenVocabDetector, "_load_model", broken)
    with pytest.raises(RuntimeError):
        OpenVocabDetector("missing.pt", ["car"], "cpu", 640)


# ------------------------------------------------------------------ GPU / weights

needs_weights = pytest.mark.skipif(not (ROOT / "yolov8s-world.pt").exists(), reason="yolov8s-world.pt missing")


@pytest.mark.slow
@needs_weights
def test_cache_has_no_text_encoder(tmp_path, monkeypatch):
    from ultralytics import YOLO

    monkeypatch.chdir(ROOT)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OpenVocabDetector("yolov8s-world.pt", ["car"], device, 640, cache_dir=tmp_path)
    cached = list(tmp_path.glob("*.pt"))
    assert len(cached) == 1
    m = YOLO(cached[0])
    assert m.model._modules.get("clip_model") is None and list(m.names.values()) == ["car"]
    # A second construction is a cache hit and needs no text encoder.
    det = OpenVocabDetector("yolov8s-world.pt", ["car"], device, 640, cache_dir=tmp_path)
    assert det.cache_hit and len(list(tmp_path.glob("*.pt"))) == 1


@pytest.mark.slow
@needs_weights
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_text_encoder_released_frees_memory(monkeypatch):
    import gc

    from ultralytics import YOLO

    monkeypatch.chdir(ROOT)
    torch.cuda.empty_cache()
    model = YOLO("yolov8s-world.pt")
    model.model.to("cuda")
    model.set_classes(["car"])
    before = torch.cuda.memory_allocated()
    model.model.clip_model = None
    gc.collect()
    torch.cuda.empty_cache()
    after = torch.cuda.memory_allocated()
    print(f"text encoder: allocated {before / 2**20:.1f} MiB before release, {after / 2**20:.1f} MiB after")
    assert after < before


@pytest.mark.slow
@needs_weights
def test_yolo_world_detects_car_on_real_frame(tmp_path, monkeypatch):
    clip = ROOT / "assets" / "realtime.mp4"
    if not clip.exists():
        pytest.skip("assets/realtime.mp4 missing")
    monkeypatch.chdir(ROOT)
    cap = cv2.VideoCapture(str(clip))
    ok, frame = cap.read()
    cap.release()
    assert ok
    device = "cuda" if torch.cuda.is_available() else "cpu"
    det = OpenVocabDetector("yolov8s-world.pt", ["car"], device, 640, cache_dir=tmp_path)
    out = det.detect(frame)
    assert len(out) >= 1 and all(d["class_name"] == "car" for d in out)
    tracked = det.track(frame)
    assert all(isinstance(d["track_id"], int) for d in tracked)


def test_cache_is_written_through_a_unique_temp_file(tmp_path):
    """Two processes building the same vocabulary must not write into the same temp file."""
    from qwerty.models import open_vocab_detector as ovd

    used = []

    class Model:
        def save(self, p):
            used.append(Path(p).name)
            Path(p).write_bytes(b"weights")

    target = tmp_path / "yolov8s-world_abc.pt"
    ovd._save_atomically(Model(), target)
    ovd._save_atomically(Model(), target)
    assert target.read_bytes() == b"weights" and len(set(used)) == 2
    assert not [p for p in tmp_path.iterdir() if p != target]


def test_one_object_named_twice_is_one_box(monkeypatch):
    # synonyms such as car / suv / vehicle must not give one object two boxes
    classes = ("person", "car", "vehicle", "motorcycle")
    twice = StubBoxes([[0, 0, 100, 100], [2, 2, 100, 100]], [0.6, 0.5], [1, 2], None)
    det = make_detector(monkeypatch, boxes=twice, classes=classes)
    assert [d["class_name"] for d in det.detect(FRAME)] == ["car"]
    assert [d["class_name"] for d in det.track(FRAME)] == ["car"]


def test_rider_and_motorcycle_keep_their_own_boxes(monkeypatch):
    # A rider boxed tightly with the bike overlaps it heavily, but they are two different objects.
    classes = ("person", "car", "vehicle", "motorcycle")
    rider = StubBoxes([[0, 0, 100, 100], [0, 6, 100, 100]], [0.6, 0.5], [0, 3], None)
    det = make_detector(monkeypatch, boxes=rider, classes=classes)
    assert sorted(d["class_name"] for d in det.detect(FRAME)) == ["motorcycle", "person"]
    assert sorted(d["class_name"] for d in det.track(FRAME)) == ["motorcycle", "person"]
    assert det.model_stub.kwargs.get("agnostic_nms", False) is False
