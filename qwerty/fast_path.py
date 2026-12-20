"""Mode A: deterministic fast path.

Each processed frame goes through perception, the rule engine and the
episode tracker. An episode ``enter`` becomes a :class:`Candidate` carrying a
three-frame strip (before / during / after). The candidate is emitted only
when its "after" frame arrives, so ``step`` never waits. Episode ``update``
and ``exit`` events are forwarded at once as :class:`EpisodeUpdate`.
"""

from __future__ import annotations

import itertools
import threading
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable, Literal

import cv2

from qwerty.config import SearchConfig
from qwerty.guardrails import EpisodeTracker
from qwerty.rules import RuleEngine
from qwerty.schemas import DetectionPlan
from qwerty.video_source import TimedFrame

__all__ = ["Candidate", "EpisodeUpdate", "FastPath", "next_candidate_id", "strip_copy"]

STRIP_LONG_SIDE = 960
_EPS = 1e-6

_id_lock = threading.Lock()
_ids = itertools.count(1)


def next_candidate_id() -> int:
    """Process-wide unique candidate id, shared by every mode."""
    with _id_lock:
        return next(_ids)


@dataclass
class Candidate:
    candidate_id: int
    mode: Literal["fast_rule", "visual_match", "semantic_action"]
    anomaly_type: str
    track_ids: tuple[int, ...]
    episode_key: tuple
    t_sec: float
    start_sec: float
    frame_idx: int
    bbox: list[float]
    detail: str
    strip: list[TimedFrame]
    end_sec: float | None = None
    similarity: float | None = None
    wall_clock: str | None = None
    needs_vlm: bool = False
    close_call: bool = False  # similarity alone could not tell this match from the runner-up


@dataclass
class EpisodeUpdate:
    episode_key: tuple
    kind: Literal["update", "exit"]
    t_sec: float


def strip_copy(tf: TimedFrame, long_side: int = STRIP_LONG_SIDE) -> TimedFrame:
    """A copy of `tf` downscaled to `long_side` (never upscaled), carrying the source size."""
    h, w = tf.frame.shape[:2]
    orig = tf.orig_size or (w, h)
    s = long_side / max(h, w)
    if s < 1.0:
        img = cv2.resize(tf.frame, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    else:
        img = tf.frame.copy()
    return TimedFrame(img, tf.t_sec, tf.frame_idx, tf.wall_clock, orig)


@dataclass
class _Pending:
    candidate: Candidate
    after_sec: float


class FastPath:
    def __init__(self, cfg: SearchConfig, plan: DetectionPlan, zones, perception,
                 emit: Callable[[Candidate], None], on_episode: Callable[[EpisodeUpdate], None]):
        self.cfg = cfg
        self.plan = plan
        self.zones = zones or {}
        self.perception = perception
        self.emit = emit
        self.on_episode = on_episode
        self.offset = float(cfg.fast.strip_offset_sec)
        self.rules: RuleEngine | None = None
        self.episodes: EpisodeTracker | None = None
        self._recent: deque[TimedFrame] = deque()
        self._pending: list[_Pending] = []
        self.timer = None  # optional StageTimer: times "perception" and "rules"

    def configure(self, width: int, height: int, fps: float) -> None:
        mode = self.cfg.fast.camera_mode
        self.perception.configure(width, height, fps)
        self.rules = RuleEngine(self.plan, self.zones, fps, (width, height), mode,
                                max_depth_m=self.cfg.base.depth.max_depth)
        self.episodes = EpisodeTracker(self.cfg.fast, fps, mode)
        self._recent.clear()
        self._pending.clear()

    def step(self, tf: TimedFrame) -> list[dict]:
        if self.rules is None or self.episodes is None:
            raise RuntimeError("FastPath.configure() must be called before step()")
        with self._stage("perception"):
            tracks = self.perception.step(tf)
        with self._stage("rules"):
            hits = self.rules.evaluate(tracks, tf.t_sec, tf.frame_idx)
            events = self.episodes.step(hits, tf.t_sec)
        small = strip_copy(tf)
        for ev in events:
            ekey = ("fast_rule", ev.key[0], ev.key[1])
            if ev.kind == "enter":
                h = ev.hit
                cand = Candidate(
                    candidate_id=next_candidate_id(), mode="fast_rule", anomaly_type=h.label,
                    track_ids=tuple(h.track_ids), episode_key=ekey, t_sec=tf.t_sec, start_sec=ev.start_sec,
                    frame_idx=tf.frame_idx, bbox=list(h.bbox), detail=h.detail,
                    strip=[self._before(tf.t_sec, small), small], wall_clock=tf.wall_clock)
                self._pending.append(_Pending(cand, tf.t_sec + self.offset))
            else:
                self.on_episode(EpisodeUpdate(ekey, ev.kind, ev.t_sec))
        self._complete(small, final=False)
        self._recent.append(small)
        keep = self.offset + 0.5
        while self._recent and self._recent[0].t_sec < tf.t_sec - keep:
            self._recent.popleft()
        return tracks

    def flush(self, tf: TimedFrame) -> None:
        if self.episodes is None:
            return
        if self._pending:
            self._complete(strip_copy(tf), final=True)
        for ev in self.episodes.close_all(tf.t_sec):
            self.on_episode(EpisodeUpdate(("fast_rule", ev.key[0], ev.key[1]), "exit", ev.t_sec))

    # -- internals --------------------------------------------------------
    def _stage(self, name: str):
        return self.timer.stage(name) if self.timer is not None else nullcontext()

    def _before(self, t: float, during: TimedFrame) -> TimedFrame:
        if not self._recent:
            return during
        target = t - self.offset
        return min(self._recent, key=lambda f: abs(f.t_sec - target))

    def _complete(self, after: TimedFrame, final: bool) -> None:
        still = []
        for p in self._pending:
            if final or after.t_sec >= p.after_sec - _EPS:
                p.candidate.strip.append(after)
                self.emit(p.candidate)
            else:
                still.append(p)
        self._pending = still
