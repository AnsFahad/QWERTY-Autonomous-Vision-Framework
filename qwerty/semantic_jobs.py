"""Semantic scanning and verification jobs (pure functions, no threads).

* :class:`ScanGate` decides when a semantic scan is worth a VLM call.
* ``build_*_job`` turn frames or candidates into a montage plus prompt text.
* :func:`map_result` turns a VLM reply (or its failure) into a
  :class:`VerifiedResult`. Any failure degrades to an unverified result; it
  never raises and never loses a rule or match candidate.

Montage tiles carry their own timestamps. The model answers with tile
numbers, and code maps them back to times.
"""

from __future__ import annotations

import difflib
from collections import deque
from dataclasses import dataclass
from typing import Literal, Mapping, Sequence

import cv2
import numpy as np

from qwerty.collision.collision_detector import format_timestamp
from qwerty.fast_path import Candidate, next_candidate_id
from qwerty.montage import build_montage, build_side_by_side, build_verify_montage, format_ts, pick_evenly
from qwerty.rules import normalized_speed
from qwerty.config import SemanticConfig
from qwerty.schemas import DetectionPlan, IncidentVerdict, MatchVerdict, ModelVerdict
from qwerty.video_source import TimedFrame
from qwerty.vlm_client import VLMResult

__all__ = ["SYSTEM_PROMPT", "ScanGate", "Job", "VerifiedResult", "build_scan_job", "build_verify_job",
           "snap_label", "map_result", "schema_for"]

SYSTEM_PROMPT = (
    "You assist a public-safety monitoring system that reviews CCTV and dashcam footage. "
    "Each image is a montage of numbered tiles; every tile shows its number and its video time. "
    "Describe only events that are clearly visible. Do not identify people by name or guess personal "
    "attributes. Be conservative: when the evidence is unclear, say there is no anomaly."
)
INSTRUCTION = ("Judge only what is visible. Answer with tile numbers, not times. "
               "If evidence is insufficient, set is_anomaly false.")

THUMB_LONG_SIDE = 160
MOTION_LAG_SEC = 0.5
INTERACTION_RATIO = 1.0
SPEED_TRIGGER = 2.5  # box heights per second
UNVERIFIED_SCAN_TRIGGERS = ("interaction", "speed")
_EPS = 1e-6


# ---------------------------------------------------------------- gating

class ScanGate:
    def __init__(self, cfg: SemanticConfig):
        self.cfg = cfg
        self._next_check: float | None = None
        self._last_scan: float | None = None
        self._thumbs: deque[tuple[float, np.ndarray]] = deque()

    def due(self, tf: TimedFrame, tracks: list[dict]) -> str | None:
        t = float(tf.t_sec)
        if self._next_check is None:
            self._next_check = t
        # Thumbnails are only needed shortly before a check.
        if tf.frame is not None and t >= self._next_check - MOTION_LAG_SEC - 0.1 - _EPS:
            self._thumbs.append((t, _thumb(tf.frame)))
            while self._thumbs and self._thumbs[0][0] < t - MOTION_LAG_SEC - 0.5:
                self._thumbs.popleft()
        if t < self._next_check - _EPS:
            return None
        self._next_check = t + self.cfg.sample_interval_sec
        trigger = self._trigger(t, tracks)
        if trigger is not None:
            self._last_scan = t
        return trigger

    def _trigger(self, t: float, tracks: list[dict]) -> str | None:
        if _interaction(tracks):
            return "interaction"
        if any((s := normalized_speed(tr)) is not None and s > SPEED_TRIGGER for tr in tracks
               if tr.get("time_since_update", 0) == 0):
            return "speed"
        if self._motion(t):
            return "motion"
        if self._last_scan is None or t - self._last_scan >= self.cfg.heartbeat_sec - _EPS:
            return "heartbeat"
        return None

    def _motion(self, t: float) -> bool:
        if len(self._thumbs) < 2 or self._thumbs[-1][0] < t - _EPS:
            return False
        now = self._thumbs[-1][1]
        older = [(ts, th) for ts, th in self._thumbs if ts <= t - MOTION_LAG_SEC + _EPS]
        if not older or older[-1][0] < t - MOTION_LAG_SEC - 0.25:
            return False
        prev = older[-1][1]
        if prev.shape != now.shape:
            return False
        return float(np.mean(cv2.absdiff(now, prev))) > self.cfg.motion_threshold


def _thumb(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    s = THUMB_LONG_SIDE / max(h, w)
    small = cv2.resize(frame, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small


def _interaction(tracks: list[dict]) -> bool:
    people = [tr for tr in tracks if tr.get("class_name") == "person" and tr.get("time_since_update", 0) == 0]
    for i in range(len(people)):
        a = people[i]["bbox"]
        for b in (p["bbox"] for p in people[i + 1:]):
            ca = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2)
            cb = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
            mean_h = ((a[3] - a[1]) + (b[3] - b[1])) / 2
            if mean_h > 0 and np.hypot(ca[0] - cb[0], ca[1] - cb[1]) / mean_h < INTERACTION_RATIO:
                return True
    return False


# ---------------------------------------------------------------- jobs

@dataclass
class Job:
    kind: Literal["scan", "verify_rule", "verify_match"]
    image: np.ndarray
    tiles: list[TimedFrame]
    text: str
    candidate: Candidate | None
    trigger: str | None


@dataclass
class VerifiedResult:
    candidate: Candidate
    verdict: IncidentVerdict
    montage: np.ndarray | None
    rejected: bool
    error: str | None


def schema_for(job: Job):
    return MatchVerdict if job.kind == "verify_match" else ModelVerdict


def _text(kind: str, plan: DetectionPlan, tiles: Sequence[TimedFrame], extra: str) -> str:
    lines = [
        f"Task: {kind}.",
        f"What to look for: {plan.vlm_rubric}",
        f"Event labels: {', '.join(plan.event_labels)}.",
        extra,
        "Tiles:",
        *(f"  tile {n}: {format_ts(t.t_sec)}" for n, t in enumerate(tiles, 1)),
        INSTRUCTION,
    ]
    return "\n".join(line for line in lines if line)


def build_scan_job(ring: list[TimedFrame], tracks_by_frame: Mapping[int, list[dict]] | None,
                   plan: DetectionPlan, window_sec: float) -> Job:
    if not ring:
        raise ValueError("build_scan_job needs at least one ring frame")
    t_end = ring[-1].t_sec
    window = [f for f in ring if f.t_sec >= t_end - window_sec - _EPS]
    tiles = pick_evenly(window, 4)
    tracks_by_frame = tracks_by_frame or {}
    boxes = [[(tr["bbox"], f"{tr.get('class_name', 'object')} {tr.get('id', '')}".strip())
              for tr in tracks_by_frame.get(f.frame_idx, [])] for f in tiles]
    image = build_montage(tiles, boxes)
    text = _text("scan", plan, tiles,
                 "Look across the tiles for any of the event labels. Report the tile with the clearest "
                 "evidence and the first and last tiles where the event is visible.")
    return Job("scan", image, tiles, text, None, None)


def build_verify_job(c: Candidate, plan: DetectionPlan, reference: np.ndarray | None = None) -> Job:
    if c.mode == "visual_match" and reference is not None:
        context = c.strip[min(1, len(c.strip) - 1)]
        image = build_side_by_side(reference, context, c.bbox)
        tiles = [context]
        text = _text("verify_match", plan, tiles,
                     "Left: the reference photo. Right: the scene, with the candidate boxed and labelled TARGET. "
                     "Decide whether TARGET is the same object or person as the reference.")
        return Job("verify_match", image, tiles, text, c, None)
    image, tiles = build_verify_montage(c.strip, c.bbox, c.anomaly_type)
    text = _text("verify_rule", plan, tiles,
                 f"A deterministic rule flagged a possible '{c.anomaly_type}' ({c.detail}). Tile 1 is before, "
                 "tile 2 is during with the target boxed, tiles 3 and 4 zoom on the target during and after. "
                 "Confirm or reject it.")
    return Job("verify_rule", image, tiles, text, c, None)


# ---------------------------------------------------------------- mapping

def snap_label(label: str, labels: list[str]) -> str:
    lab = (label or "").strip().lower()
    if not lab or not labels:
        return "other"
    low = [x.lower() for x in labels]
    if lab in low:
        return labels[low.index(lab)]
    for orig, x in zip(labels, low):
        if x and (x in lab or lab in x):
            return orig
    close = difflib.get_close_matches(lab, low, n=1, cutoff=0.6)
    return labels[low.index(close[0])] if close else "other"


def _frame_box(tf: TimedFrame) -> list[float]:
    w, h = tf.orig_size or (tf.frame.shape[1], tf.frame.shape[0])
    return [0.0, 0.0, float(w), float(h)]


def _scan_candidate(job: Job, label: str, t_idx: int, first: int, last: int, detail: str) -> Candidate:
    tiles = job.tiles
    first, last = min(first, last), max(first, last)
    ev = tiles[min(t_idx, len(tiles)) - 1]
    return Candidate(
        candidate_id=next_candidate_id(), mode="semantic_action", anomaly_type=label, track_ids=(),
        episode_key=("semantic_action", label), t_sec=ev.t_sec,
        start_sec=tiles[min(first, len(tiles)) - 1].t_sec, end_sec=tiles[min(last, len(tiles)) - 1].t_sec,
        frame_idx=ev.frame_idx, bbox=_frame_box(ev), detail=detail, strip=list(tiles), wall_clock=ev.wall_clock)


NO_VLM_ERRORS = frozenset({"local_only", "unavailable"})


def map_result(job: Job, r: VLMResult, plan: DetectionPlan, require_verification: bool) -> VerifiedResult | None:
    value = r.value if r is not None else None
    error = (r.error if r is not None else "error:missing_result") if value is None else None
    expected = schema_for(job)
    if value is not None and not isinstance(value, expected):
        value, error = None, "invalid_output"

    if value is None:
        return _unverified(job, error or "invalid_output")

    if isinstance(value, MatchVerdict):
        c = job.candidate
        verdict = IncidentVerdict(
            is_anomaly=value.is_match, mode=c.mode, anomaly_type="visual_match", severity="medium",
            confidence=value.confidence, reasoning=value.reasoning,
            evidence_timestamp=format_timestamp(job.tiles[0].t_sec), verification_status="vlm_verified")
        return VerifiedResult(c, verdict, job.image, require_verification and not value.is_match, None)

    tiles = job.tiles
    ev_tile = tiles[min(value.evidence_tile, len(tiles)) - 1]
    if job.kind == "scan":
        if not value.is_anomaly:
            return None
        label = snap_label(value.anomaly_type, plan.event_labels)
        c = _scan_candidate(job, label, value.evidence_tile, value.first_tile, value.last_tile,
                            f"semantic scan ({job.trigger or 'scan'})")
    else:
        c = job.candidate
        label = c.anomaly_type
    verdict = IncidentVerdict(
        is_anomaly=value.is_anomaly, mode=c.mode, anomaly_type=label, severity=value.severity,
        confidence=value.confidence, reasoning=value.reasoning,
        evidence_timestamp=format_timestamp(ev_tile.t_sec), verification_status="vlm_verified")
    return VerifiedResult(c, verdict, job.image, require_verification and not value.is_anomaly, None)


def _unverified(job: Job, error: str) -> VerifiedResult | None:
    if job.kind == "scan":
        # Only a run with no VLM at all reports unverified scan activity; an online scan that cannot be made
        # (rate limit, budget, timeout, bad reply) is skipped rather than reported.
        if job.trigger not in UNVERIFIED_SCAN_TRIGGERS or error.split(":")[0] not in NO_VLM_ERRORS:
            return None
        label = f"{job.trigger}_activity"
        n = len(job.tiles)
        c = _scan_candidate(job, label, n, 1, n, f"semantic scan trigger: {job.trigger}")
        verdict = IncidentVerdict(
            is_anomaly=True, mode="semantic_action", anomaly_type=label, severity="low", confidence=0.3,
            reasoning=f"not verified: {error}", evidence_timestamp=format_timestamp(c.t_sec),
            verification_status="unverified_deterministic_fallback")
        return VerifiedResult(c, verdict, job.image, False, error)
    c = job.candidate
    verdict = IncidentVerdict(
        is_anomaly=True, mode=c.mode, anomaly_type=c.anomaly_type, severity="medium", confidence=0.5,
        reasoning=f"not verified: {error}", evidence_timestamp=format_timestamp(c.t_sec),
        verification_status="unverified_deterministic_fallback")
    return VerifiedResult(c, verdict, job.image, False, error)
