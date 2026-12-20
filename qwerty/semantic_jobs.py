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
from qwerty.rules import is_person, normalized_speed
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
               "Set is_anomaly true only when the event described under 'What to look for' itself is visible. "
               "If evidence is insufficient, set is_anomaly false.")
# Scenes that look like an event without being it, by event: (label words, [(look-alike, prompt words that ask
# for the look-alike itself)]). A look-alike the prompt asks for is never excluded.
LOOK_ALIKES = (
    (("collision", "crash", "accident", "impact"),
     [("a near miss", ("near miss",)), ("a skid or swerve without contact", ("skid", "swerve"))]),
    (("fight", "assault", "attack", "violence", "brawl", "altercation"),
     [("people standing or walking together", ("walking", "standing", "together", "group")),
      ("play or sport", ("play", "sport", "game"))]),
)

THUMB_LONG_SIDE = 160
MOTION_LAG_SEC = 0.5
THUMB_STEP_SEC = 0.1  # thumbnails kept for the motion check, at most this often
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
        self._last_check: float | None = None
        # Latest box of each live track, and union box of each close person pair, since the last check.
        self._boxes: dict = {}
        self._pairs: dict = {}
        self._thumbs: deque[tuple[float, np.ndarray, float]] = deque()  # (t, thumbnail, thumb px per source px)

    def due(self, tf: TimedFrame, tracks: list[dict]) -> str | None:
        t = float(tf.t_sec)
        if self._next_check is None:
            self._next_check = t
        at_check = t >= self._next_check - _EPS
        if tf.frame is not None and (at_check or not self._thumbs or t - self._thumbs[-1][0] >= THUMB_STEP_SEC - _EPS):
            # The whole window since the last check counts: a pause at the check instant must not hide it.
            src_w = tf.orig_size[0] if tf.orig_size else tf.frame.shape[1]
            thumb = _thumb(tf.frame)
            self._thumbs.append((t, thumb, thumb.shape[1] / float(src_w)))
        live = [tr for tr in tracks if tr.get("time_since_update", 0) == 0]
        for n, tr in enumerate(live):
            self._boxes[tr.get("id", -1 - n)] = list(tr["bbox"])
        self._pairs.update(_close_pairs(live))
        if not at_check:
            return None
        start = self._last_check if self._last_check is not None else t - MOTION_LAG_SEC
        self._last_check = t
        self._next_check = t + self.cfg.sample_interval_sec
        trigger = self._trigger(t, start, tracks)
        self._boxes, self._pairs = {}, {}
        while self._thumbs and self._thumbs[0][0] < t - MOTION_LAG_SEC - 0.3:
            self._thumbs.popleft()
        if trigger is not None:
            self._last_scan = t
        return trigger

    def _trigger(self, t: float, start: float, tracks: list[dict]) -> str | None:
        live = [tr for tr in tracks if tr.get("time_since_update", 0) == 0]
        diffs = self._diffs(t, start)
        thr = self.cfg.motion_threshold
        if diffs is not None and any(_region_motion(diffs, box) > thr for box in self._pairs.values()):
            return "interaction"
        if any((s := normalized_speed(tr)) is not None and s > SPEED_TRIGGER for tr in live):
            return "speed"
        if diffs is not None and (float(diffs[0].mean(axis=(1, 2)).max()) > thr
                                  or any(_region_motion(diffs, box) > thr for box in self._boxes.values())):
            return "motion"
        if self._last_scan is None or t - self._last_scan >= self.cfg.heartbeat_sec - _EPS:
            return "heartbeat"
        return None

    def _diffs(self, t: float, start: float) -> tuple[np.ndarray, float] | None:
        """Abs diffs (stacked, N x h x w) of each thumbnail in (start, t] vs the one MOTION_LAG_SEC earlier,
        with the thumbnail scale; None when there is no pair.

        Both thumbnails of a pair lie at or after `start`, so a change already seen by the last check
        is not counted again."""
        thumbs = [x for x in self._thumbs if start - _EPS <= x[0] <= t + _EPS]
        out = []
        scale = None
        j = 0
        for ts, now, sc in thumbs:
            while j + 1 < len(thumbs) and thumbs[j + 1][0] <= ts - MOTION_LAG_SEC + _EPS:
                j += 1
            pt, prev, _ = thumbs[j]
            if pt > ts - MOTION_LAG_SEC + _EPS or pt < ts - MOTION_LAG_SEC - 0.25 or prev.shape != now.shape:
                continue
            if out and now.shape != out[0].shape:
                continue
            out.append(cv2.absdiff(now, prev))
            scale = sc
        return (np.stack(out), scale) if out else None


def _region_motion(diffs: tuple[np.ndarray, float], box) -> float:
    """Largest mean abs diff inside `box` (source pixels) over the stacked diffs; 0 when the box covers
    less than 2 x 2 thumbnail pixels."""
    stack, s = diffs
    h, w = stack.shape[-2:]
    x1, y1 = max(0, int(box[0] * s)), max(0, int(box[1] * s))
    x2, y2 = min(w, int(np.ceil(box[2] * s))), min(h, int(np.ceil(box[3] * s)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return 0.0
    region = stack[..., y1:y2, x1:x2]
    return float(region.reshape(region.shape[0], -1).mean(axis=1).max()) if stack.ndim == 3 else float(region.mean())


def _thumb(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    s = THUMB_LONG_SIDE / max(h, w)
    small = cv2.resize(frame, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small


def _close_pairs(live: list[dict]) -> dict:
    """Union boxes of person pairs whose centre distance is under INTERACTION_RATIO mean box heights,
    keyed by the pair's track ids."""
    people = [(tr.get("id", -1 - n), tr["bbox"]) for n, tr in enumerate(live) if is_person(tr.get("class_name"))]
    if len(people) < 2:
        return {}
    ids = [i for i, _ in people]
    b = np.asarray([box for _, box in people], dtype=np.float64)
    cx, cy, hgt = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 3] - b[:, 1]
    dist = np.hypot(cx[:, None] - cx[None, :], cy[:, None] - cy[None, :])
    mean_h = (hgt[:, None] + hgt[None, :]) / 2
    close = np.triu((mean_h > 0) & (dist < INTERACTION_RATIO * mean_h), k=1)
    out = {}
    for i, j in zip(*np.nonzero(close)):
        a, c = b[i], b[j]
        out[tuple(sorted((ids[i], ids[j])))] = [min(a[0], c[0]), min(a[1], c[1]), max(a[2], c[2]), max(a[3], c[3])]
    return out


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
        _look_alikes(plan),
        "Tiles:",
        *(f"  tile {n}: {format_ts(t.t_sec)}" for n, t in enumerate(tiles, 1)),
        INSTRUCTION,
    ]
    return "\n".join(line for line in lines if line)


def _look_alikes(plan: DetectionPlan) -> str:
    labels = " ".join(plan.event_labels).lower()
    prompt = (plan.prompt or "").lower()
    items = []
    for words, alikes in LOOK_ALIKES:
        if any(w in labels for w in words):
            items += [text for text, asked in alikes if not any(w in prompt for w in asked) and text not in items]
    if not items:
        return ""
    return f"Looks similar but is not that event: {'; '.join(items)}."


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
    verdict = IncidentVerdict(  # an unchecked close call must not look as sure as a clear hit
        is_anomaly=True, mode=c.mode, anomaly_type=c.anomaly_type, severity="low" if c.close_call else "medium",
        confidence=0.3 if c.close_call else 0.5,
        reasoning=f"not verified: {error}", evidence_timestamp=format_timestamp(c.t_sec),
        verification_status="unverified_deterministic_fallback")
    return VerifiedResult(c, verdict, job.image, False, error)
