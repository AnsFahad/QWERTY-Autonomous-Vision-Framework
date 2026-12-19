"""ID stitching for ByteTrack IDs.

ByteTrack gives an object a new ID after an occlusion or a missed stretch. The stitcher keeps its own
stable IDs: a new ByteTrack ID takes over the stable ID of a recently lost track of the same class
whose recent boxes it overlaps (historical IoU), and otherwise starts a new one.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from qwerty.tracking.tracker import historical_iou

__all__ = ["IdStitcher"]


@dataclass
class _Track:
    raw_id: int  # the ByteTrack ID that currently carries this stable ID
    class_name: str
    last_seen: float
    boxes: deque = field(default_factory=deque)  # newest last


class IdStitcher:
    def __init__(self, decay: float = 0.88, window: int = 15, iou_threshold: float = 0.30,
                 max_gap_sec: float = 1.5) -> None:
        self.decay = decay
        self.window = window
        self.iou_threshold = iou_threshold
        self.max_gap_sec = max_gap_sec
        self.reset()

    def reset(self) -> None:
        self._tracks: dict[int, _Track] = {}  # stable ID -> track
        self._stable_of: dict[int, int] = {}  # ByteTrack ID -> stable ID
        self._next_id = 1

    def map(self, t_sec: float, raw: list[dict]) -> list[dict]:
        """Detections with `track_id` replaced by the stable ID; repeats of an ID in one frame are dropped."""
        self._prune(t_sec)
        dets: dict[int, dict] = {}
        for d in raw:
            dets.setdefault(int(d["track_id"]), d)

        assigned = {rid: self._stable_of[rid] for rid in dets if rid in self._stable_of}
        taken = set(assigned.values())
        new = [rid for rid in dets if rid not in assigned]

        scored = []
        for rid in new:
            for sid, track in self._tracks.items():
                if track.class_name != dets[rid]["class_name"]:
                    continue
                score = historical_iou(list(reversed(track.boxes)), dets[rid]["bbox"], self.decay, self.window)
                if score >= self.iou_threshold:
                    scored.append((score, rid, sid))
        for _, rid, sid in sorted(scored, key=lambda s: s[0], reverse=True):
            if rid not in assigned and sid not in taken:
                assigned[rid] = sid
                taken.add(sid)

        out = []
        for rid, d in dets.items():
            sid = assigned.get(rid)
            if sid is None:
                sid = self._next_id
                self._next_id += 1
            track = self._tracks.get(sid)
            if track is None:
                track = self._tracks[sid] = _Track(rid, d["class_name"], t_sec, deque(maxlen=self.window))
            elif track.raw_id != rid:
                self._stable_of.pop(track.raw_id, None)
                track.raw_id = rid
            self._stable_of[rid] = sid
            track.class_name = d["class_name"]
            track.last_seen = t_sec
            track.boxes.append(list(d["bbox"]))
            out.append(dict(d, track_id=sid))
        return out

    def _prune(self, t_sec: float) -> None:
        for sid in [s for s, tr in self._tracks.items() if t_sec - tr.last_seen > self.max_gap_sec]:
            del self._stable_of[self._tracks.pop(sid).raw_id]
