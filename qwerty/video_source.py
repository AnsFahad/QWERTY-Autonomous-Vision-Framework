"""Files, webcams and streams as a sequence of frames with exact timestamps.

Files: each processed frame is stamped with its container start time (CAP_PROP_POS_MSEC read after
decoding), and every `stride`-th source frame is decoded so the loop runs near `process_fps`.
Live sources: a grabber thread keeps only the newest frame, so a slow consumer drops backlog
instead of falling behind; lost connections are retried with back-off.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Iterator

import cv2
import numpy as np

log = logging.getLogger(__name__)

LIVE_PREFIXES = ("rtsp://", "rtsps://", "http://", "https://")  # may be live; see STREAM_PREFIXES
STREAM_PREFIXES = ("rtsp://", "rtsps://")  # always live; an http(s) link is live only if its length is unknown
DEFAULT_FPS = 30.0
CLOSE_JOIN_SEC = 5.0  # how long close() waits for the reader thread
MIN_VALID_FPS = 5.0
MAX_VALID_FPS = 240.0  # above this the container reported a timebase, not a frame rate


@dataclass
class TimedFrame:
    frame: np.ndarray
    t_sec: float
    frame_idx: int
    wall_clock: str | None = None
    orig_size: tuple[int, int] | None = None


class VideoOpenError(RuntimeError):
    """The video source could not be opened or its first frame could not be read."""


def mask_url(text: str) -> str:
    """`text` with the user name and password of any URL in it replaced by ***."""
    return re.sub(r"(?i)\b([a-z][a-z0-9+.-]*://)[^/\s'\"]*@", r"\1***@", text)


def _wall_clock() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


class VideoSource:
    def __init__(self, source: str | int, process_fps: float | None = 30.0, reconnect_attempts: int = 5,
                 reconnect_backoff_sec: float = 2.0,
                 capture_factory: Callable[..., cv2.VideoCapture] = cv2.VideoCapture) -> None:
        self.source = source
        url = str(source).lower()
        self.is_live = isinstance(source, int) or url.startswith(STREAM_PREFIXES)
        self.reconnect_attempts = reconnect_attempts
        self.reconnect_backoff_sec = reconnect_backoff_sec
        self._factory = capture_factory
        self.drops = 0

        self._cap = self._factory(source)
        if self._cap is None or not self._cap.isOpened():
            raise VideoOpenError(mask_url(f"cannot open video source: {source!r}"))
        meta_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        valid_meta = MIN_VALID_FPS < meta_fps <= MAX_VALID_FPS
        self.src_fps = meta_fps if valid_meta else DEFAULT_FPS

        ok, frame = self._cap.read()
        if not ok or frame is None:
            self._cap.release()
            raise VideoOpenError(mask_url(f"cannot read the first frame of: {source!r}"))
        self.height, self.width = frame.shape[:2]
        if url.startswith(LIVE_PREFIXES) and not self.is_live:
            # A link to a video file has a length and is read like a file, with media timestamps.
            self.is_live = float(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0) <= 0

        if self.is_live:
            self.stride = 1
            self.total_frames: int | None = None
        else:
            self.stride = max(1, round(self.src_fps / process_fps)) if process_fps else 1
            count = float(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            self.total_frames = int(count) if count > 0 else None
        self.process_fps = self.src_fps / self.stride

        self._first = (frame, float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0))
        self._ahead: list[tuple[np.ndarray, float]] = []  # frames read early, served before the capture
        if not self.is_live and not valid_meta:
            self._measure_rate(process_fps)
        self._start = time.monotonic()
        self._stop = threading.Event()
        self._cond = threading.Condition()
        self._latest: tuple[np.ndarray, float, str, int] | None = None
        self._ended = False
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ files

    def _measure_rate(self, process_fps: float | None) -> None:
        """Read the second frame to measure the rate from the timestamps; keep it for iteration."""
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return
        pos = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
        self._ahead.append((frame, pos))
        delta_ms = pos - self._first[1]
        if delta_ms > 0 and MIN_VALID_FPS < 1000.0 / delta_ms <= MAX_VALID_FPS:
            self.src_fps = 1000.0 / delta_ms
            self.stride = max(1, round(self.src_fps / process_fps)) if process_fps else 1
            self.process_fps = self.src_fps / self.stride

    def _read(self) -> tuple[bool, np.ndarray | None, float]:
        if self._ahead:
            frame, pos = self._ahead.pop(0)
            return True, frame, pos
        ok, frame = self._cap.read()
        return ok, frame, float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)

    def _grab(self) -> bool:
        if self._ahead:
            self._ahead.pop(0)
            return True
        return self._cap.grab()

    def _iter_file(self) -> Iterator[TimedFrame]:
        frame, pos_ms = self._first
        idx = 0
        t0 = 0.0
        use_index = False
        last_t = -1.0
        while not self._stop.is_set():
            t = pos_ms / 1000.0
            if idx == 0:
                t0 = t if t > 0.5 / self.src_fps else 0.0
                t_sec = t - t0 if t > 0 else 0.0
            else:
                if not use_index and (pos_ms <= 0 or t - t0 <= last_t):
                    use_index = True
                t_sec = idx / self.src_fps if use_index else t - t0
            last_t = t_sec
            yield TimedFrame(frame, t_sec, idx)

            for _ in range(self.stride - 1):
                if not self._grab():
                    return
                idx += 1
            ok, frame, pos_ms = self._read()
            if not ok or frame is None:
                return
            idx += 1

    # ------------------------------------------------------------------- live

    def _publish(self, frame: np.ndarray, seq: int) -> None:
        with self._cond:
            self._latest = (frame, time.monotonic() - self._start, _wall_clock(), seq)
            self._cond.notify_all()

    def _reconnect(self, attempt: int) -> bool:
        """One reopen attempt after `attempt` consecutive failures, with a linear back-off."""
        try:
            self._cap.release()
        except Exception:  # noqa: BLE001
            pass
        if self._stop.is_set():
            return False
        if self.reconnect_backoff_sec:
            self._stop.wait(self.reconnect_backoff_sec * attempt)
            if self._stop.is_set():
                return False
        log.warning("reconnecting to %s (attempt %d/%d)", mask_url(str(self.source)), attempt,
                    self.reconnect_attempts)
        try:
            cap = self._factory(self.source)
        except Exception:  # noqa: BLE001
            return False
        if cap is not None and cap.isOpened():
            self._cap = cap
            return True
        return False

    def _grab_loop(self) -> None:
        seq = 0
        failures = 0  # consecutive failures; only a frame that is actually read resets it
        self._publish(self._first[0], seq)
        try:
            while not self._stop.is_set():
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    while failures < self.reconnect_attempts and not self._stop.is_set():
                        failures += 1
                        if self._reconnect(failures):
                            break
                    else:
                        break
                    continue
                failures = 0
                seq += 1
                self._publish(frame, seq)
        finally:
            with self._cond:
                self._ended = True
                self._cond.notify_all()
            if self._stop.is_set():
                self._release()  # close() left the capture to this thread

    def _iter_live(self) -> Iterator[TimedFrame]:
        self._start = time.monotonic()  # stream time starts now, not when the source was opened before setup
        self._thread = threading.Thread(target=self._grab_loop, name="video-grabber", daemon=True)
        self._thread.start()
        last_seq = -1
        while not self._stop.is_set():
            with self._cond:
                while not self._ended and (self._latest is None or self._latest[3] == last_seq):
                    self._cond.wait(0.5)
                    if self._stop.is_set():
                        return
                if self._latest is None or self._latest[3] == last_seq:
                    return  # ended with nothing new
                frame, t_sec, wall, seq = self._latest
            self.drops += seq - last_seq - 1
            last_seq = seq
            yield TimedFrame(frame, t_sec, seq, wall_clock=wall)

    # ----------------------------------------------------------------- public

    def __iter__(self) -> Iterator[TimedFrame]:
        return self._iter_live() if self.is_live else self._iter_file()

    def close(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=CLOSE_JOIN_SEC)
            if self._thread.is_alive():
                return  # still inside read(); the reader releases the capture when that returns
        self._release()

    def _release(self) -> None:
        try:
            self._cap.release()
        except Exception:  # noqa: BLE001
            pass
