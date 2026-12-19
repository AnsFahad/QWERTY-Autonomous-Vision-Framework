"""Episode tracking for fast-rule hits.

A rule hit becomes an episode only after it persists for a few processed
frames (with small gaps tolerated) and, for dashcam collisions, passes a
metric-depth sanity check. An active episode emits ``update`` events while
the hit continues and one ``exit`` once it has been absent for
``exit_hold_sec``. After an exit the same key is cooled down: its hits are
ignored for ``cooldown_sec``, so one long condition yields one episode.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from qwerty.config import FastPathConfig
from qwerty.rules import RuleHit

__all__ = ["EpisodeEvent", "EpisodeTracker"]

_EPS = 1e-6


@dataclass
class EpisodeEvent:
    kind: Literal["enter", "update", "exit"]
    key: tuple  # (rule_index, track_ids)
    hit: RuleHit | None
    t_sec: float  # enter/update: this frame; exit: the last frame the hit was seen
    start_sec: float


@dataclass
class _KeyState:
    phase: str  # "pending" | "active" | "cooldown"
    start_sec: float
    last_sec: float  # last qualifying frame
    count: int = 1
    last_hit: RuleHit | None = None
    exit_sec: float = 0.0  # when the exit was decided (cooldown anchor)


class EpisodeTracker:
    def __init__(self, cfg: FastPathConfig, fps: float, camera_mode: str):
        self.cfg = cfg
        self.fps = float(fps)
        self.camera_mode = camera_mode
        self._states: dict[tuple, _KeyState] = {}
        self._depth: dict[int, tuple[float, float]] = {}  # track_id -> (depth, t_sec)

    # -- public -----------------------------------------------------------
    def step(self, hits: list[RuleHit], t_sec: float) -> list[EpisodeEvent]:
        t = float(t_sec)
        events: list[EpisodeEvent] = []
        seen: set[tuple] = set()
        for h in hits:
            key = (h.rule_index, tuple(h.track_ids))
            if key in seen:
                continue
            seen.add(key)
            if not self._depth_ok(h, t):
                continue
            ev = self._on_hit(key, h, t)
            if ev is not None:
                events.append(ev)
        for key, st in list(self._states.items()):
            if key in seen:
                continue
            if st.phase == "active" and t - st.last_sec >= self.cfg.exit_hold_sec - _EPS:
                events.append(EpisodeEvent("exit", key, st.last_hit, st.last_sec, st.start_sec))
                st.phase, st.exit_sec = "cooldown", t
        self._prune(t)
        return events

    def close_all(self, t_sec: float) -> list[EpisodeEvent]:
        events = []
        for key, st in self._states.items():
            if st.phase == "active":
                events.append(EpisodeEvent("exit", key, st.last_hit, st.last_sec, st.start_sec))
                st.phase, st.exit_sec = "cooldown", float(t_sec)
        return events

    def active_keys(self) -> list[tuple]:
        return [k for k, st in self._states.items() if st.phase == "active"]

    # -- internals --------------------------------------------------------
    def _on_hit(self, key: tuple, h: RuleHit, t: float) -> EpisodeEvent | None:
        cfg = self.cfg
        st = self._states.get(key)
        if st is not None and st.phase == "cooldown":
            if t - st.exit_sec < cfg.cooldown_sec - _EPS:
                return None  # hits during cooldown are ignored
            st = None
        if st is None or (st.phase == "pending" and t - st.last_sec > cfg.gap_tolerance_sec + _EPS):
            st = _KeyState("pending", start_sec=t, last_sec=t, count=1, last_hit=h)
            self._states[key] = st
        elif st.phase == "pending":
            st.count += 1
            st.last_sec, st.last_hit = t, h
        else:  # active
            st.last_sec, st.last_hit = t, h
            return EpisodeEvent("update", key, h, t, st.start_sec)
        if st.count >= cfg.persistence_frames:
            st.phase = "active"
            return EpisodeEvent("enter", key, h, t, st.start_sec)
        return None

    def _depth_ok(self, h: RuleHit, t: float) -> bool:
        if h.rule_type != "collision_ttc" or self.camera_mode != "dashcam":
            return True
        cfg = self.cfg
        ok = True
        for tid, d in zip(h.track_ids, h.depths):
            d = float(d)
            if not math.isfinite(d) or d < cfg.min_depth_m or d > cfg.max_depth_m:
                ok = False
            prev = self._depth.get(tid)
            if prev is not None and math.isfinite(d) and abs(d - prev[0]) > cfg.max_depth_jump_m:
                ok = False
            self._depth[tid] = (d, t)
        return ok

    def _prune(self, t: float) -> None:
        cfg = self.cfg
        for key in [k for k, st in self._states.items()
                    if (st.phase == "cooldown" and t - st.exit_sec > cfg.cooldown_sec)
                    or (st.phase == "pending" and t - st.last_sec > cfg.gap_tolerance_sec + _EPS)]:
            del self._states[key]
        for tid in [i for i, (_, ts) in self._depth.items() if t - ts > cfg.cooldown_sec]:
            del self._depth[tid]
