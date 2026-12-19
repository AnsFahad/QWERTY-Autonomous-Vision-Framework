"""ID stitching for ByteTrack IDs.

Identity pass-through for now: every ID maps to itself. The historical-IoU
stitcher that re-links a new ID to a recently lost track replaces it.
"""

from __future__ import annotations

from typing import TypeVar

__all__ = ["IdStitcher"]

T = TypeVar("T")


class IdStitcher:
    def __init__(self, decay: float = 0.88, window: int = 15, iou_threshold: float = 0.30,
                 max_gap_sec: float = 1.5) -> None:
        self.decay = decay
        self.window = window
        self.iou_threshold = iou_threshold
        self.max_gap_sec = max_gap_sec

    def map(self, t_sec: float, raw: T) -> T:
        return raw

    def reset(self) -> None:
        pass
