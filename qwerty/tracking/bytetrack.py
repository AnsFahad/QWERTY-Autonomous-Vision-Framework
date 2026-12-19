"""ByteTrack set up for open-vocabulary detections of fast objects.

Two changes from the Ultralytics defaults:
- scores are not fused into the match cost: open-vocabulary scores sit around 0.3-0.5, and fusing
  them scales the IoU down until few matches pass;
- boxes are compared after enlarging each one by `buffer_scale` of its width and height on every
  side (buffered IoU), so an object whose boxes in consecutive processed frames barely overlap still
  matches. This also covers the activation of new tracks, whose threshold ByteTrack fixes in code.

Each reported box is the detection matched in that frame, not the buffered or Kalman-predicted box.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["BufferedByteTracker"]


def _base_args() -> dict[str, Any]:
    import ultralytics
    from ultralytics.utils import YAML

    path = Path(ultralytics.__file__).parent / "cfg" / "trackers" / "bytetrack.yaml"
    return dict(YAML.load(path))


class BufferedByteTracker:
    def __init__(self, buffer_scale: float = 0.5, frame_rate: int = 30, **overrides: Any) -> None:
        from ultralytics.trackers.byte_tracker import BYTETracker, STrack
        from ultralytics.utils import IterableSimpleNamespace

        class _Track(STrack):
            def __init__(self, xywh, score, cls, box) -> None:
                super().__init__(xywh, score, cls)
                self.det_box = [float(v) for v in box]

            @property
            def xyxy(self) -> np.ndarray:
                x1, y1, x2, y2 = STrack.xyxy.fget(self)
                dx, dy = (x2 - x1) * buffer_scale, (y2 - y1) * buffer_scale
                return np.array([x1 - dx, y1 - dy, x2 + dx, y2 + dy])

            def update(self, new_track, frame_id: int) -> None:
                super().update(new_track, frame_id)
                self.det_box = new_track.det_box

            def re_activate(self, new_track, frame_id: int, new_id: bool = False) -> None:
                super().re_activate(new_track, frame_id, new_id)
                self.det_box = new_track.det_box

        class _Tracker(BYTETracker):
            def init_track(self, results, img=None):
                if len(results) == 0:
                    return []
                xywh = np.concatenate([results.xywh, np.arange(len(results)).reshape(-1, 1)], axis=-1)
                return [_Track(w, s, c, b) for w, s, c, b in zip(xywh, results.conf, results.cls, results.xyxy)]

        args = {**_base_args(), "fuse_score": False, **overrides}
        self._tracker = _Tracker(IterableSimpleNamespace(**args), frame_rate=frame_rate)

    def update(self, dets: np.ndarray) -> list[tuple[int, list[float], float, int]]:
        """`dets` rows are [x1, y1, x2, y2, score, cls]; returns the tracks matched in this frame."""
        from ultralytics.engine.results import Boxes

        arr = np.asarray(dets, np.float32).reshape(-1, 6)
        self._tracker.update(Boxes(arr, (1, 1)))
        return [(int(t.track_id), list(t.det_box), float(t.score), int(t.cls))
                for t in self._tracker.tracked_stracks if t.is_activated]

    def reset(self) -> None:
        self._tracker.reset()
