"""Mode C: background VLM worker.

The main thread calls :meth:`SemanticWorker.observe` on every processed
frame and :meth:`submit_candidate` for rule and match candidates. Both only
copy data and enqueue; they never wait for a model call. One daemon
dispatcher thread feeds an executor, serving the verify lane before the scan
lane. Every result, including every failure, comes back through a queue
that only :meth:`poll_results` (main thread) reads.
"""

from __future__ import annotations

import itertools
import queue
import threading
import time
from collections import deque
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Literal

import numpy as np

from qwerty.config import SearchConfig
from qwerty.fast_path import Candidate, strip_copy
from qwerty.lanes import DropOldestQueue, VerifyQueue
from qwerty.montage import pick_evenly
from qwerty.schemas import DetectionPlan
from qwerty.semantic_jobs import (SYSTEM_PROMPT, Job, ScanGate, VerifiedResult, build_scan_job, build_verify_job,
                                  map_result, schema_for)
from qwerty.video_source import TimedFrame
from qwerty.vlm_client import VLMResult

__all__ = ["SemanticWorker"]

_EPS = 1e-6
_ids = itertools.count(1)


@dataclass
class _Spec:
    kind: Literal["scan", "verify"]
    candidate: Candidate | None = None
    ring: list[TimedFrame] = field(default_factory=list)
    tracks: dict[int, list[dict]] = field(default_factory=dict)
    trigger: str | None = None
    id: int = field(default_factory=lambda: next(_ids))
    abandoned: bool = False
    unanswered: bool = False  # a scan the VLM never answered


def _error_result(error: str) -> VLMResult:
    return VLMResult(value=None, error=error, model=None, stop_reason=None, input_tokens=0, output_tokens=0,
                     cost_usd=0.0, latency_sec=0.0)


class SemanticWorker:
    def __init__(self, cfg: SearchConfig, plan: DetectionPlan, vlm, reference: np.ndarray | None = None,
                 executor_factory: Callable[[int], Executor] = ThreadPoolExecutor, recorded: bool = False):
        """`recorded`: the source is a file, so scans may wait for the VLM instead of being dropped."""
        self.cfg = cfg
        self.plan = plan
        self.vlm = vlm
        self.reference = None if reference is None else reference.copy()
        self.recorded = recorded
        self._executor_factory = executor_factory
        self.no_vlm_error = "unavailable"  # error reported when no VLM is configured (e.g. "local_only")
        sem = cfg.semantic
        self._gate = ScanGate(sem)
        self._scan_q: DropOldestQueue[_Spec] = DropOldestQueue(
            sem.file_scan_queue_size if recorded else sem.scan_queue_size)
        self._verify_q: VerifyQueue[_Spec] = VerifyQueue(sem.verify_queue_size)
        self._results: queue.Queue[VerifiedResult] = queue.Queue()
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._inflight: dict[int, _Spec] = {}
        self._executor: Executor | None = None
        self._thread: threading.Thread | None = None
        # main-thread state
        self._ring: deque[TimedFrame] = deque()
        self._ring_tracks: dict[int, list[dict]] = {}
        self._last_ring_t: float | None = None
        self._stats = {"scans": 0, "failed_scans": 0, "verifications": 0, "overflow_unverified": 0,
                       "drain_unverified": 0}

    # -- lifecycle ----------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None:
            return
        self._executor = self._executor_factory(self.cfg.semantic.max_concurrent_calls)
        self._thread = threading.Thread(target=self._dispatch, name="qwerty-semantic-dispatch", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)

    # -- main thread --------------------------------------------------------
    def observe(self, tf: TimedFrame, tracks: list[dict]) -> None:
        sem = self.cfg.semantic
        t = tf.t_sec
        if tf.frame is not None and (self._last_ring_t is None or t - self._last_ring_t >= 1.0 / sem.ring_fps - _EPS):
            self._last_ring_t = t
            self._ring.append(strip_copy(tf, sem.ring_long_side))
            self._ring_tracks[tf.frame_idx] = [
                {"id": tr.get("id"), "class_name": tr.get("class_name", "object"), "bbox": list(tr["bbox"])}
                for tr in tracks if tr.get("time_since_update", 0) == 0]
            keep = sem.window_sec + 1.0
            while self._ring and self._ring[0].t_sec <= t - keep + _EPS:
                old = self._ring.popleft()
                self._ring_tracks.pop(old.frame_idx, None)
        if not self.plan.needs_semantic_scan or not self._ring:
            return
        trigger = self._gate.due(tf, tracks)
        if trigger is not None:
            # Keep only the tiles the scan sends, so a long queue holds a few frames per scan, not the ring.
            t_end = self._ring[-1].t_sec  # as build_scan_job measures the window
            window = [f for f in self._ring if f.t_sec >= t_end - sem.window_sec - _EPS]
            tiles = pick_evenly(window, 4)
            self._scan_q.put(_Spec("scan", ring=tiles, trigger=trigger,
                                   tracks={f.frame_idx: self._ring_tracks.get(f.frame_idx, []) for f in tiles}))
            self._wake.set()

    def submit_candidate(self, c: Candidate) -> None:
        spec = _Spec("verify", candidate=c)
        if self._verify_q.put(spec):
            self._wake.set()
            return
        with self._lock:
            self._stats["overflow_unverified"] += 1
        self._put(self._fallback(spec, "verify_queue_full"))

    def poll_results(self) -> list[VerifiedResult]:
        out = []
        while True:
            try:
                out.append(self._results.get_nowait())
            except queue.Empty:
                return out

    def drain_budget(self) -> float:
        """Seconds to wait at the end of the run: a recorded file also gets time for each scan still waiting."""
        sem = self.cfg.semantic
        if not self.recorded:
            return sem.drain_timeout_sec
        with self._lock:
            waiting = len(self._scan_q) + sum(s.kind == "scan" for s in self._inflight.values())
        return sem.drain_timeout_sec + waiting * sem.file_drain_sec_per_scan

    def drain(self, timeout_sec: float) -> None:
        end = time.monotonic() + max(0.0, timeout_sec)
        while True:
            with self._lock:
                idle = not self._inflight and len(self._verify_q) == 0 and len(self._scan_q) == 0
            if idle:
                return
            if time.monotonic() >= end:
                break
            self._wake.set()
            time.sleep(0.01)
        with self._lock:
            left = self._verify_q.drain_all()
            for spec in self._inflight.values():
                spec.abandoned = True
                if spec.kind == "verify":
                    left.append(spec)
                else:
                    self._count_cut_off_scan()
            self._inflight.clear()
            while self._scan_q.get_nowait() is not None:
                self._count_cut_off_scan()
            self._stats["drain_unverified"] += len(left)
        for spec in left:
            self._put(self._fallback(spec, "drain_timeout"))

    def _count_cut_off_scan(self) -> None:
        """Called with the lock held, for a scan the end of the run left without an answer."""
        self._stats["scans"] += 1
        self._stats["failed_scans"] += 1

    def stats(self) -> dict:
        with self._lock:
            return {**self._stats, "dropped_scans": self._scan_q.dropped}

    # -- worker side --------------------------------------------------------
    def _dispatch(self) -> None:
        limit = max(1, int(self.cfg.semantic.max_concurrent_calls))
        while not self._stop.is_set():
            spec = None
            with self._lock:
                if len(self._inflight) < limit:
                    spec = self._verify_q.get_nowait() or self._scan_q.get_nowait()
                    if spec is not None:
                        self._inflight[spec.id] = spec
            if spec is None:
                self._wake.wait(0.05)
                self._wake.clear()
                continue
            try:
                self._executor.submit(self._run, spec)
            except RuntimeError:  # executor already shut down
                with self._lock:
                    self._inflight.pop(spec.id, None)
                    if spec.kind == "scan" and not spec.abandoned:
                        self._count_cut_off_scan()
                if spec.kind == "verify":
                    self._put(self._fallback(spec, "error:shutdown"))
                return

    def _run(self, spec: _Spec) -> None:
        try:
            res = self._execute(spec)
        except Exception as e:  # any failure degrades; nothing is lost
            spec.unanswered = spec.kind == "scan"
            res = self._fallback(spec, f"error:{type(e).__name__}")
        with self._lock:
            self._inflight.pop(spec.id, None)
            if spec.abandoned:
                return
            self._stats["scans" if spec.kind == "scan" else "verifications"] += 1
            self._stats["failed_scans"] += spec.unanswered
        self._put(res)
        self._wake.set()

    def _execute(self, spec: _Spec) -> VerifiedResult | None:
        vcfg, sem = self.cfg.vlm, self.cfg.semantic
        if spec.kind == "scan":
            job = build_scan_job(spec.ring, spec.tracks, self.plan, sem.window_sec)
            job.trigger = spec.trigger
            lane, wait, effort = "scan", (sem.file_scan_wait_sec if self.recorded else 0.0), vcfg.scan_effort
        else:
            job = build_verify_job(spec.candidate, self.plan, reference=self.reference)
            lane, wait, effort = "verify", sem.verify_wait_sec, vcfg.verifier_effort
        if self.vlm is None:
            r = _error_result(self.no_vlm_error)
        else:
            r = self.vlm.ask(SYSTEM_PROMPT, job.text, [job.image], schema_for(job), effort,
                             vcfg.verifier_timeout_sec, lane, wait)
        if spec.kind == "scan":
            # "local_only" means the user asked for no VLM, so nothing failed.
            spec.unanswered = r.value is None and r.error != "local_only"
        return map_result(job, r, self.plan, vcfg.require_verification)

    def _fallback(self, spec: _Spec, error: str) -> VerifiedResult | None:
        if spec.kind == "verify":
            c = spec.candidate
            kind = "verify_match" if c.mode == "visual_match" else "verify_rule"
            job = Job(kind, None, list(c.strip), "", c, None)
        else:
            t_end = spec.ring[-1].t_sec if spec.ring else 0.0
            window = [f for f in spec.ring if f.t_sec >= t_end - self.cfg.semantic.window_sec - _EPS]
            tiles = pick_evenly(window, 4)
            if not tiles:
                return None
            job = Job("scan", None, tiles, "", None, spec.trigger)
        return map_result(job, _error_result(error), self.plan, self.cfg.vlm.require_verification)

    def _put(self, res: VerifiedResult | None) -> None:
        if res is not None:
            self._results.put(res)
