"""Crash lane: feeds 2 s windows of the video to the dashcam crash model on a worker thread and turns runs of
high scores into collision candidates.

The frame loop only samples frames at 8 fps, keeps a 224 x 224 copy and hands full windows to a bounded queue:
a live source drops a window when the queue is full, a recorded file waits for a slot (file_wait_sec) so no
window is lost. One worker thread batches windows, runs the model and posts (start, end, probability) back.
Busy traffic can keep the score high for minutes, so each window is compared with the median of the last
`baseline_sec` seconds (in log-odds): only a rise above the drive's own usual level counts as an alarm.
`poll` (called on the loop's thread) turns consecutive windows above the threshold into one candidate - mode
fast_rule, type collision, the whole frame boxed - plus an exit update for its episode, so the candidate goes
through the same verification, fallback and incident merging as the deterministic rules.
A model failure is recorded in `stats["error"]` and the lane stops scoring; it never raises into the loop.
"""
from __future__ import annotations

import logging
import math
import queue
import threading
from collections import deque
from dataclasses import dataclass
from statistics import median

import numpy as np

from qwerty.config import CrashModelConfig
from qwerty.fast_path import Candidate, EpisodeUpdate, next_candidate_id, strip_copy
from qwerty.models.crash_model import FPS, FRAMES, small_frame, to_model_input
from qwerty.video_source import TimedFrame

log = logging.getLogger(__name__)
_EPS = 1e-6
_STRIP_EVERY_SEC = 0.5
_MIN_HISTORY = 4  # windows needed before the usual level is trusted


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


@dataclass
class _Alarm:
    start: float
    end: float
    peak_t: float
    peak_p: float
    peak_rise: float
    frame_idx: int
    wall_clock: str | None


class CrashLane:
    def __init__(self, cfg: CrashModelConfig, model, recorded: bool) -> None:
        self.cfg, self.model, self.recorded = cfg, model, recorded
        self._stride = max(1, round(cfg.stride_sec * FPS))
        self._ring: deque[tuple[float, int, str | None, np.ndarray]] = deque(maxlen=FRAMES)
        self._since = 0
        self._next_tick = 0.0
        self._recent: deque[TimedFrame] = deque()
        self._next_strip = 0.0
        self._size: tuple[int, int] | None = None
        self._jobs: queue.Queue = queue.Queue(maxsize=max(1, cfg.queue_size))
        self._results: queue.Queue = queue.Queue()
        self._pending = 0  # windows handed to the worker and not yet posted back
        self._lock = threading.Lock()
        self._idle = threading.Condition(self._lock)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._alarm: _Alarm | None = None
        self._history: deque[tuple[float, float]] = deque()  # (window end, log-odds), for the usual level
        self._serial = 0
        self.stats = {"windows_scored": 0, "windows_dropped": 0, "alarms": 0, "model_sec": 0.0, "error": None}

    # ------------------------------------------------------------------ worker
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="crash-lane", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def _run(self) -> None:
        import time

        while not self._stop.is_set():
            try:
                first = self._jobs.get(timeout=0.1)
            except queue.Empty:
                continue
            batch = [first]
            while len(batch) < self.cfg.batch:
                try:
                    batch.append(self._jobs.get_nowait())
                except queue.Empty:
                    break
            probs = None
            if self.stats["error"] is None:
                try:
                    t0 = time.perf_counter()
                    x = np.stack([to_model_input(w[4]) for w in batch])
                    probs = np.asarray(self.model.score(x), dtype=np.float32).reshape(-1)
                    self.stats["model_sec"] += time.perf_counter() - t0
                except Exception as e:  # the lane must never take the run down
                    self.stats["error"] = f"{type(e).__name__}: {e}"
                    log.warning("crash model failed; no more crash windows are scored: %s", self.stats["error"])
            for i, w in enumerate(batch):
                if probs is not None:
                    self.stats["windows_scored"] += 1
                    self._results.put((w[0], w[1], w[2], w[3], float(probs[i])))
            with self._lock:
                self._pending -= len(batch)
                self._idle.notify_all()

    # ------------------------------------------------------------- frame loop
    def observe(self, tf: TimedFrame) -> None:
        """Called for every frame; cheap, and blocks only a recorded file while the model catches up."""
        if self._size is None:
            h, w = tf.frame.shape[:2]
            self._size = tf.orig_size or (w, h)
        if tf.t_sec + _EPS >= self._next_strip:
            self._recent.append(strip_copy(tf))
            self._next_strip = tf.t_sec + _STRIP_EVERY_SEC
            while self._recent and self._recent[0].t_sec < tf.t_sec - self.cfg.keep_sec:
                self._recent.popleft()
        if tf.t_sec + _EPS < self._next_tick:
            return
        while self._next_tick <= tf.t_sec + _EPS:
            self._next_tick += 1.0 / FPS
        self._ring.append((tf.t_sec, tf.frame_idx, tf.wall_clock, small_frame(tf.frame)))
        self._since += 1
        if len(self._ring) < FRAMES or self._since < self._stride:
            return
        self._since = 0
        first, last = self._ring[0], self._ring[-1]
        job = (first[0], last[0], last[1], last[2], np.stack([r[3] for r in self._ring]))
        with self._lock:
            self._pending += 1
        try:
            if self.recorded:
                self._jobs.put(job, timeout=self.cfg.file_wait_sec)
            else:
                self._jobs.put_nowait(job)
        except queue.Full:
            with self._lock:
                self._pending -= 1
            self.stats["windows_dropped"] += 1

    def poll(self) -> tuple[list[Candidate], list[EpisodeUpdate]]:
        cands: list[Candidate] = []
        updates: list[EpisodeUpdate] = []
        while True:
            try:
                start, end, idx, wall, p = self._results.get_nowait()
            except queue.Empty:
                break
            a = self._alarm
            rise = self._rise(end, p)
            if rise + _EPS >= _logit(self.cfg.threshold):
                if a is None:
                    self._alarm = _Alarm(start, end, end, p, rise, idx, wall)
                else:
                    a.end = end
                    if rise > a.peak_rise:
                        a.peak_t, a.peak_p, a.peak_rise, a.frame_idx, a.wall_clock = end, p, rise, idx, wall
            elif a is not None and end - a.end >= self.cfg.merge_sec:
                self._close(cands, updates)
        return cands, updates

    def _rise(self, end: float, p: float) -> float:
        """The window's log-odds above the drive's usual level. A quiet drive (median below 0.5) subtracts nothing."""
        z = _logit(p)
        if self.cfg.baseline_sec <= 0:
            return z
        while self._history and self._history[0][0] < end - self.cfg.baseline_sec:
            self._history.popleft()
        usual = median(h[1] for h in self._history) if len(self._history) >= _MIN_HISTORY else 0.0
        self._history.append((end, z))
        return z - max(usual, 0.0)

    def finish(self, timeout: float) -> tuple[list[Candidate], list[EpisodeUpdate]]:
        """Wait (up to `timeout`) for windows still with the model, then report every alarm, open ones too."""
        with self._lock:
            self._idle.wait_for(lambda: self._pending <= 0, timeout=timeout)
        cands, updates = self.poll()
        if self._alarm is not None:
            self._close(cands, updates)
        return cands, updates

    # ------------------------------------------------------------------ alarms
    def _nearest(self, t: float) -> TimedFrame | None:
        return min(self._recent, key=lambda f: abs(f.t_sec - t)) if self._recent else None

    def _close(self, cands: list[Candidate], updates: list[EpisodeUpdate]) -> None:
        a, self._alarm = self._alarm, None
        self._serial += 1
        self.stats["alarms"] += 1
        key = ("crash_model", self._serial)
        strip = [f for f in (self._nearest(a.peak_t - 1.0), self._nearest(a.peak_t), self._nearest(a.end + 0.5))
                 if f is not None]
        w, h = self._size or (0, 0)
        cands.append(Candidate(
            candidate_id=next_candidate_id(), mode="fast_rule", anomaly_type="collision", track_ids=(),
            episode_key=key, t_sec=a.peak_t, start_sec=a.start, frame_idx=a.frame_idx, bbox=[0, 0, w, h],
            detail=f"dashcam crash model: peak risk {a.peak_p:.2f}", strip=strip, end_sec=a.end,
            wall_clock=a.wall_clock))
        updates.append(EpisodeUpdate(key, "exit", a.end))
