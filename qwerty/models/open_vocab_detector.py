"""YOLO-World open-vocabulary detector with buffered ByteTrack and an on-disk vocabulary cache.

The text encoder is only needed to embed the class names. It is released right after
`set_classes`, and the cached model is saved without it, so later runs never load it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import uuid
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from qwerty.models.yolo_detector import YOLODetector

log = logging.getLogger(__name__)

SYNTHETIC_COCO_CAR = 2


def _file_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _save_atomically(model: Any, path: Path) -> None:
    """Write through a temp file unique to this process, so concurrent runs never share one."""
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.pt")
    try:
        model.save(str(tmp))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def vocab_cache_name(stem: str, classes: Sequence[str], weights_sha1: str, imgsz: int,
                     ultralytics_version: str | None = None) -> str:
    """File name of the cached model for one vocabulary, weights file, library version and size."""
    if ultralytics_version is None:
        import ultralytics

        ultralytics_version = ultralytics.__version__
    payload = json.dumps([list(classes), weights_sha1, ultralytics_version, str(imgsz)])
    return f"{stem}_{hashlib.sha1(payload.encode('utf-8')).hexdigest()[:10]}.pt"


class OpenVocabDetector:
    def __init__(self, weights: str, classes: list[str], device: str, imgsz: int, track_conf: float = 0.1,
                 report_conf: float = 0.25, half: bool = False, cache_dir: Path = Path("runs/cache"),
                 synthetic_fallback: bool = False, track_buffer_scale: float = 0.5) -> None:
        self.weights = weights
        self.classes = list(classes)
        self.imgsz = imgsz
        self.track_conf = track_conf
        self.report_conf = report_conf
        self.cache_dir = Path(cache_dir)
        self.synthetic_fallback = synthetic_fallback
        self.cache_hit = False
        if synthetic_fallback and "car" not in self.classes:
            raise ValueError("synthetic_fallback needs 'car' in classes")
        self._car_index = self.classes.index("car") if "car" in self.classes else -1

        self.device = device
        try:
            import torch

            if device.startswith("cuda") and not torch.cuda.is_available():
                self.device = "cpu"
        except ImportError:
            self.device = "cpu"
        self.half = bool(half and self.device.startswith("cuda"))

        try:
            self.model = self._load_model()
        except Exception as exc:
            if not synthetic_fallback:
                raise RuntimeError(f"could not load detector '{weights}': {exc}") from exc
            log.warning("detector unavailable (%s); using the synthetic-feed detector", type(exc).__name__)
            self.model = None
        self._tracker = None
        if self.model is not None:
            from qwerty.tracking.bytetrack import BufferedByteTracker

            self._tracker = BufferedByteTracker(track_buffer_scale)

    # ------------------------------------------------------------------ model

    def _load_model(self) -> Any:
        from ultralytics import YOLO

        weights = Path(self.weights)
        if not weights.exists():
            YOLO(self.weights)  # fetches a named release asset into the working folder
        name = vocab_cache_name(weights.stem, self.classes, _file_sha1(weights), self.imgsz)
        path = self.cache_dir / name
        if path.exists():
            self.cache_hit = True
            return YOLO(str(path))

        model = YOLO(str(weights))
        model.set_classes(list(self.classes))  # set_classes may mutate its argument
        model.model.clip_model = None  # release the text encoder before caching
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        _save_atomically(model, path)
        return model

    # -------------------------------------------------------------- inference

    def _boxes_to_dicts(self, boxes: Any) -> list[dict]:
        if boxes is None:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        out = []
        for i in range(len(xyxy)):
            score = float(conf[i])
            if score < self.report_conf:
                continue
            cid = int(cls[i])
            d = {
                "bbox": [float(v) for v in xyxy[i][:4]],
                "score": score,
                "class_id": cid,
                "class_name": self.classes[cid] if 0 <= cid < len(self.classes) else f"obj_{cid}",
            }
            out.append(d)
        return out

    def _synthetic(self, frame: np.ndarray) -> list[dict]:
        dets = YOLODetector._detect_synthetic_vehicles(self, frame)  # stateless colour-blob detector
        for d in dets:
            if d["class_id"] == SYNTHETIC_COCO_CAR:
                d["class_id"] = self._car_index
                d["class_name"] = "car"
        return dets

    def detect(self, frame: np.ndarray) -> list[dict]:
        if self.model is None:
            return self._synthetic(frame)
        results = self.model.predict(frame, imgsz=self.imgsz, conf=self.report_conf, half=self.half,
                                     agnostic_nms=True, device=self.device, verbose=False)
        dets = self._boxes_to_dicts(results[0].boxes if results else None)
        if not dets and self.synthetic_fallback:
            dets = self._synthetic(frame)
        return dets

    def track(self, frame: np.ndarray) -> list[dict]:
        """Detections down to `track_conf`, tracked; every track matched in this frame is reported."""
        if self.model is None or self._tracker is None:
            raise RuntimeError("tracking needs the detector model; use detect() with the historical IoU tracker")
        results = self.model.predict(frame, imgsz=self.imgsz, conf=self.track_conf, half=self.half,
                                     agnostic_nms=True, device=self.device, verbose=False)
        boxes = results[0].boxes if results else None
        rows = np.zeros((0, 6), np.float32)
        if boxes is not None and len(boxes.conf):
            rows = np.column_stack([boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy()])
        elif self.synthetic_fallback:
            dets = self._synthetic(frame)
            if dets:
                rows = np.array([[*d["bbox"], d["score"], d["class_id"]] for d in dets], np.float32)
        out = []
        for tid, box, score, cid in self._tracker.update(rows):
            out.append({"bbox": box, "score": score, "class_id": cid, "track_id": tid,
                        "class_name": self.classes[cid] if 0 <= cid < len(self.classes) else f"obj_{cid}"})
        return out

    def reset_tracking(self) -> None:
        if self._tracker is not None:
            self._tracker.reset()
