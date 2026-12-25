"""Incident log: turns verified results and episode updates into incidents.

Main thread only. Image files (snapshots, montages) are handed to a small
writer thread so the frame loop never waits on disk; ``finalise`` waits for
it. ``incidents.jsonl`` gets a line when an episode can no longer grow: it
has exited (or is a semantic scan) and the merge gap has passed, or the run
ended. Live lines carry provisional ids; final ids, sequential by start
time, are assigned by ``finalise`` and used in every other report.
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import queue
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from qwerty.collision.collision_detector import format_timestamp
from qwerty.fast_path import EpisodeUpdate
from qwerty.schemas import Incident, IncidentVerdict
from qwerty.semantic_jobs import VerifiedResult
from qwerty.video_source import TimedFrame

__all__ = ["IncidentLog", "print_incidents"]

SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3, "critical": 4}
MODE_RANK = {"fast_rule": 3, "visual_match": 2, "semantic_action": 1}
CSV_FIELDS = [
    "incident_id", "mode", "anomaly_type", "severity", "confidence", "verification_status",
    "start_timestamp", "peak_timestamp", "end_timestamp", "start_sec", "peak_sec", "end_sec",
    "track_ids", "similarity", "also_detected_by", "evidence_timestamp", "reasoning", "detail",
    "wall_clock", "snapshot_paths", "montage_path",
]
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
# Event names that mean the same kind of event; a scan label naming one word of a family belongs to it.
EVENT_FAMILIES = (
    ("collision", "crash", "accident", "impact"),
    ("fight", "assault", "attack", "violence", "brawl", "altercation", "interaction"),
)


def _family(label: str) -> int | None:
    text = label.lower()
    return next((n for n, words in enumerate(EVENT_FAMILIES) if any(w in text for w in words)), None)


# Words that say an object was seen, not what it is: "suv_detected" and "detect_suv" name the same thing.
_SEEN_WORDS = frozenset({"detect", "detected", "detection", "present", "presence", "visible", "seen", "spotted",
                         "found", "identified", "appears", "object", "a", "an", "the", "is", "in", "of"})


def _object_key(label: str) -> frozenset[str]:
    return frozenset(w for w in re.findall(r"[a-z0-9]+", label.lower()) if w not in _SEEN_WORDS)


def _score(v: IncidentVerdict) -> float:
    return v.confidence * SEVERITY_RANK.get(v.severity, 1)


def _verdict_key(v: IncidentVerdict) -> tuple:
    """Within one episode: a verified verdict wins, then the peak score."""
    return (v.verification_status == "vlm_verified", _score(v))


def _rank(v: IncidentVerdict) -> tuple:
    """Across modes: a verified verdict wins, then confidence, then the more specific mode."""
    return (v.verification_status == "vlm_verified", v.confidence, MODE_RANK.get(v.mode, 0))


@dataclass
class _Episode:
    serial: int
    mode: str
    anomaly_type: str
    track_ids: tuple[int, ...]
    verdict: IncidentVerdict
    start: float
    end: float
    peak: float
    peak_score: float
    wall_clock: str | None
    detail: str
    similarity: float | None = None
    snapshots: list[str] = field(default_factory=list)
    montage: str | None = None
    exited: bool = False
    written: bool = False
    keys: set = field(default_factory=set)  # episode keys that point at this episode


def _active(ep: _Episode) -> bool:
    """Still open on its own: tracked episodes until their exit. Scans never get an exit, so never."""
    return not ep.exited and ep.mode != "semantic_action"


class _ImageWriter:
    def __init__(self) -> None:
        self._q: queue.Queue = queue.Queue()
        self._t = threading.Thread(target=self._loop, name="qwerty-image-writer", daemon=True)
        self._t.start()

    def put(self, path: Path, image: np.ndarray) -> None:
        self._q.put((path, image))

    def flush(self) -> None:
        self._q.join()

    def _loop(self) -> None:
        while True:
            path, image = self._q.get()
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(path), image)
            except Exception:
                pass  # a failed snapshot never stops the run
            finally:
                self._q.task_done()


# Updates for an episode whose verdict has not arrived are kept this long; the VLM answers well within it.
PENDING_KEEP_SEC = 300.0


class IncidentLog:
    def __init__(self, run_dir: Path, merge_gap_sec: float, semantic_merge_gap_sec: float):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.merge_gap_sec = merge_gap_sec
        self.semantic_merge_gap_sec = semantic_merge_gap_sec
        self._episodes: list[_Episode] = []  # every episode, for the final report
        self._live: list[_Episode] = []  # episodes not yet written to incidents.jsonl
        self._by_key: dict[tuple, _Episode] = {}  # keys of live episodes only
        self._pending: dict[tuple, tuple[float, bool]] = {}  # episode_key -> (latest t, exited)
        self._now = 0.0
        self._serial = 0
        self._rejected = 0
        self._writer = _ImageWriter()
        self._final: list[Incident] | None = None

    @property
    def rejected(self) -> int:
        return self._rejected

    # -- intake --------------------------------------------------------------
    def add(self, r: VerifiedResult) -> Incident | None:
        c, v = r.candidate, r.verdict
        end = c.end_sec if c.end_sec is not None else c.t_sec
        self._now = max(self._now, end)
        if r.rejected:
            self._rejected += 1
            self._pending.pop(c.episode_key, None)
            self._append("rejected.jsonl", {
                "candidate_id": c.candidate_id, "mode": c.mode, "anomaly_type": c.anomaly_type,
                "track_ids": list(c.track_ids), "t_sec": c.t_sec, "start_sec": c.start_sec,
                "timestamp": format_timestamp(c.t_sec), "verdict": v.model_dump(), "error": r.error,
                "detail": c.detail})
            self._flush_closed()
            return None
        ep = self._find(c, end)
        if ep is None:
            ep = self._open(r, end)
        else:
            ep.start = min(ep.start, c.start_sec)
            ep.end = max(ep.end, end)
            ep.exited = False
            if c.similarity is not None:
                ep.similarity = max(ep.similarity or 0.0, c.similarity)
            if _score(v) > ep.peak_score:
                ep.peak, ep.peak_score, ep.wall_clock = c.t_sec, _score(v), c.wall_clock
            if _verdict_key(v) > _verdict_key(ep.verdict):
                ep.verdict = v
        self._by_key[c.episode_key] = ep
        ep.keys.add(c.episode_key)
        buffered = self._pending.pop(c.episode_key, None)
        if buffered is not None:
            t, exited = buffered
            ep.end = max(ep.end, t)
            ep.exited = ep.exited or exited
        self._flush_closed()
        return self._incident(ep, ep.serial)

    def on_episode(self, u: EpisodeUpdate) -> None:
        self._now = max(self._now, u.t_sec)
        ep = self._by_key.get(u.episode_key)
        if ep is None or ep.written:
            t, exited = self._pending.get(u.episode_key, (u.t_sec, False))
            self._pending[u.episode_key] = (max(t, u.t_sec), exited or u.kind == "exit")
        else:
            ep.end = max(ep.end, u.t_sec)
            if u.kind == "exit":
                ep.exited = True
        self._flush_closed()

    # -- episodes ------------------------------------------------------------
    def _gap(self, mode: str) -> float:
        return self.semantic_merge_gap_sec if mode == "semantic_action" else self.merge_gap_sec

    def _find(self, c, end: float) -> _Episode | None:
        # Results can arrive out of order, so the gap is checked on both sides of the episode.
        def near(ep: _Episode) -> bool:
            gap = self._gap(c.mode)
            return c.start_sec - ep.end <= gap and ep.start - end <= gap

        ep = self._by_key.get(c.episode_key)
        if ep is not None and not ep.written and (_active(ep) or near(ep)):
            return ep
        for ep in reversed(self._live):
            if (not ep.written and ep.mode == c.mode and ep.anomaly_type == c.anomaly_type
                    and ep.track_ids == tuple(c.track_ids) and near(ep)):
                return ep
        return None

    def _open(self, r: VerifiedResult, end: float) -> _Episode:
        c, v = r.candidate, r.verdict
        self._serial += 1
        ep = _Episode(serial=self._serial, mode=c.mode, anomaly_type=c.anomaly_type, track_ids=tuple(c.track_ids),
                      verdict=v, start=c.start_sec, end=end, peak=c.t_sec, peak_score=_score(v),
                      wall_clock=c.wall_clock, detail=c.detail, similarity=c.similarity)
        self._episodes.append(ep)
        self._live.append(ep)
        for name, tf, boxed in _snapshot_frames(c.strip):
            rel = f"snapshots/ep{ep.serial}_{name}.jpg"
            self._writer.put(self.run_dir / rel, _boxed(tf, c.bbox) if boxed else tf.frame.copy())
            ep.snapshots.append(rel)
        if r.montage is not None:
            rel = f"montages/{c.candidate_id}.jpg"
            self._writer.put(self.run_dir / rel, r.montage.copy())
            ep.montage = rel
        return ep

    def _flush_closed(self) -> None:
        still_live = []
        for ep in self._live:
            if not ep.written and not _active(ep) and self._now - ep.end > self._gap(ep.mode):
                self._write_live(ep)
            if ep.written:
                for k in ep.keys:
                    if self._by_key.get(k) is ep:
                        del self._by_key[k]
            else:
                still_live.append(ep)
        self._live = still_live
        horizon = self._now - PENDING_KEEP_SEC
        if self._pending and min(t for t, _ in self._pending.values()) < horizon:
            self._pending = {k: v for k, v in self._pending.items() if v[0] >= horizon}

    def _write_live(self, ep: _Episode) -> None:
        ep.written = True
        self._append("incidents.jsonl", self._incident(ep, ep.serial).model_dump())

    def _incident(self, ep: _Episode, incident_id: int, also: list[str] | None = None) -> Incident:
        return Incident(
            incident_id=incident_id, verdict=ep.verdict, track_ids=sorted(ep.track_ids),
            start_sec=ep.start, peak_sec=ep.peak, end_sec=ep.end,
            start_timestamp=format_timestamp(ep.start), peak_timestamp=format_timestamp(ep.peak),
            end_timestamp=format_timestamp(ep.end), similarity=ep.similarity, snapshot_paths=list(ep.snapshots),
            montage_path=ep.montage, detail=ep.detail, wall_clock=ep.wall_clock, also_detected_by=also or [])

    # -- finalise -----------------------------------------------------------
    def finalise(self) -> list[Incident]:
        if self._final is not None:
            return self._final
        for ep in self._episodes:
            if not ep.written:
                self._write_live(ep)
        self._writer.flush()
        groups = self._cross_mode_groups()
        merged = []
        for group in groups:
            primary = max(group, key=lambda e: _rank(e.verdict))
            others = sorted({e.mode for e in group if e is not primary and e.mode != primary.mode})
            inc = self._incident(primary, 0, others)
            inc.start_sec = min(e.start for e in group)
            inc.end_sec = max(e.end for e in group)
            inc.start_timestamp = format_timestamp(inc.start_sec)
            inc.end_timestamp = format_timestamp(inc.end_sec)
            inc.track_ids = sorted({t for e in group for t in e.track_ids})
            sims = [e.similarity for e in group if e.similarity is not None]
            inc.similarity = max(sims) if sims else None
            merged.append((primary, inc))
        merged.sort(key=lambda p: (p[1].start_sec, p[1].peak_sec))
        out = []
        for n, (primary, inc) in enumerate(merged, 1):
            inc.incident_id = n
            inc.snapshot_paths = [self._rename(p, f"ep{primary.serial}_", f"{n}_") for p in inc.snapshot_paths]
            out.append(inc)
        self._final = out
        return out

    def _cross_mode_groups(self) -> list[list[_Episode]]:
        groups: list[list[_Episode]] = []
        for ep in sorted(self._episodes, key=lambda e: e.start):
            for g in groups:
                if any(self._object_match(ep, e) for e in g):
                    g.append(ep)
                    break
                same = [e for e in g if e.mode == ep.mode]
                if same:
                    # Pieces of one event split by out-of-order results; never two different events.
                    if any(self._same_mode_match(ep, e) for e in same):
                        g.append(ep)
                        break
                    continue
                if any(self._cross_match(ep, e) for e in g):
                    g.append(ep)
                    break
            else:
                groups.append([ep])
        return groups

    def _same_mode_match(self, a: _Episode, b: _Episode) -> bool:
        gap = self._gap(a.mode)
        if (a.anomaly_type.lower() == b.anomaly_type.lower() and a.track_ids == b.track_ids
                and a.start - b.end <= gap and b.start - a.end <= gap):
            return True
        # Untracked scans that overlap in time and name the same kind of event ("fight", "attack") are one event.
        return (a.mode == "semantic_action" and not a.track_ids and not b.track_ids
                and a.start <= b.end and b.start <= a.end
                and _family(a.anomaly_type) is not None and _family(a.anomaly_type) == _family(b.anomaly_type))

    def _object_match(self, a: _Episode, b: _Episode) -> bool:
        """One object reported by the detector and by scans under names like "suv_detected" and "detect_suv".
        Events (collision, fight) keep their stricter rules; two tracked objects stay apart unless they share a
        track."""
        if _family(a.anomaly_type) is not None or _family(b.anomaly_type) is not None:
            return False
        key = _object_key(a.anomaly_type)
        if not key or key != _object_key(b.anomaly_type):
            return False
        if a.track_ids and b.track_ids and not set(a.track_ids) & set(b.track_ids):
            return False
        gap = max(self._gap(a.mode), self._gap(b.mode))
        return a.start - b.end <= gap and b.start - a.end <= gap

    def _cross_match(self, a: _Episode, b: _Episode) -> bool:
        if a.anomaly_type.lower() != b.anomaly_type.lower():
            # A rule and a scan can name one event differently ("person_interaction", "fight"): the same
            # moment and the same kind of event make them one incident.
            fam = _family(a.anomaly_type)
            return (fam is not None and fam == _family(b.anomaly_type)
                    and "semantic_action" in (a.mode, b.mode) and a.start <= b.end and b.start <= a.end
                    and (not a.track_ids or not b.track_ids or bool(set(a.track_ids) & set(b.track_ids))))
        if a.start - b.end > self.merge_gap_sec or b.start - a.end > self.merge_gap_sec:
            return False
        return not a.track_ids or not b.track_ids or bool(set(a.track_ids) & set(b.track_ids))

    def _rename(self, rel: str, old: str, new: str) -> str:
        p = Path(rel)
        if not p.name.startswith(old):
            return rel
        target = p.with_name(new + p.name[len(old):])
        src, dst = self.run_dir / p, self.run_dir / target
        if src.exists() and not dst.exists():
            # incidents.jsonl already points at the provisional name, so keep it: a hard link costs no space.
            try:
                os.link(src, dst)
            except OSError:
                shutil.copyfile(src, dst)
        return target.as_posix()

    # -- reports -------------------------------------------------------------
    def write_reports(self, summary: dict) -> None:
        incs = self.finalise()
        (self.run_dir / "incidents.json").write_text(
            json.dumps([i.model_dump() for i in incs], indent=2), encoding="utf-8")
        with open(self.run_dir / "incidents.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            w.writeheader()
            for i in incs:
                w.writerow({k: _csv_safe(v) for k, v in _csv_row(i).items()})
        jsonl = self.run_dir / "incidents.jsonl"
        if not jsonl.exists():
            jsonl.touch()
        counts = {"incidents": len(incs), "rejected": self._rejected,
                  "by_mode": {m: sum(1 for i in incs if i.verdict.mode == m) for m in MODE_RANK},
                  "unverified": sum(1 for i in incs if i.verdict.verification_status != "vlm_verified")}
        (self.run_dir / "summary.json").write_text(json.dumps({**summary, **counts}, indent=2, default=str),
                                                   encoding="utf-8")

    def print_report(self) -> None:
        print_incidents(self.finalise())

    def _append(self, name: str, row: dict) -> None:
        with open(self.run_dir / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")


def print_incidents(incs: list[Incident]) -> None:
    if not incs:
        print("No incidents found.")
        return
    header = f"{'#':>3}  {'start':>9}  {'peak':>9}  {'end':>9}  {'mode':<15}  {'type':<18}  {'sev':<8}  " \
             f"{'conf':>4}  {'status':<20}  tracks"
    print(header)
    print("-" * len(header))
    for i in incs:
        v = i.verdict
        print(f"{i.incident_id:>3}  {i.start_timestamp:>9}  {i.peak_timestamp:>9}  {i.end_timestamp:>9}  "
              f"{v.mode:<15}  {v.anomaly_type[:18]:<18}  {v.severity:<8}  {v.confidence:>4.2f}  "
              f"{v.verification_status:<20}  {','.join(map(str, i.track_ids)) or '-'}")


def _snapshot_frames(strip: list[TimedFrame]) -> list[tuple[str, TimedFrame, bool]]:
    if not strip:
        return []
    if len(strip) == 1:
        return [("during", strip[0], True)]
    if len(strip) == 3:
        return [("before", strip[0], False), ("during", strip[1], True), ("after", strip[2], False)]
    return [("before", strip[0], False), ("during", strip[len(strip) // 2], True), ("after", strip[-1], False)]


def _boxed(tf: TimedFrame, bbox) -> np.ndarray:
    img = tf.frame.copy()
    k = img.shape[1] / float(tf.orig_size[0]) if tf.orig_size else 1.0
    x1, y1, x2, y2 = (int(round(float(v) * k)) for v in bbox)
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    return img


def _csv_row(i: Incident) -> dict:
    v = i.verdict
    return {
        "incident_id": i.incident_id, "mode": v.mode, "anomaly_type": v.anomaly_type, "severity": v.severity,
        "confidence": v.confidence, "verification_status": v.verification_status,
        "start_timestamp": i.start_timestamp, "peak_timestamp": i.peak_timestamp, "end_timestamp": i.end_timestamp,
        "start_sec": i.start_sec, "peak_sec": i.peak_sec, "end_sec": i.end_sec,
        "track_ids": " ".join(map(str, i.track_ids)), "similarity": "" if i.similarity is None else i.similarity,
        "also_detected_by": " ".join(i.also_detected_by), "evidence_timestamp": v.evidence_timestamp,
        "reasoning": v.reasoning, "detail": i.detail, "wall_clock": i.wall_clock or "",
        "snapshot_paths": " ".join(i.snapshot_paths), "montage_path": i.montage_path or "",
    }


def _csv_safe(value):
    """Neutralise spreadsheet formulas in free-text cells."""
    if isinstance(value, str) and value.startswith(_FORMULA_PREFIXES):
        return "'" + value
    return value
