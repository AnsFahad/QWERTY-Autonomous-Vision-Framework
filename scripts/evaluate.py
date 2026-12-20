"""Evaluation metrics: incident precision and recall against labelled events, detector recall and
ID switches against reference boxes.

Boxes are [x1, y1, x2, y2] in pixels. Per-frame inputs are lists with one entry per frame.

Ground truth is JSON: {"video": str, "events": [{"type": str, "start_sec": float, "end_sec": float}]}.

Command line:
    python scripts/evaluate.py --gt eval/synthetic_collision.json --run runs/<run folder>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qwerty.tracking.tracker import compute_box_iou  # noqa: E402

Box = Sequence[float]


def _greedy_pairs(preds: Sequence[Box], refs: Sequence[Box], iou: float) -> list[tuple[int, int]]:
    """One-to-one (pred index, ref index) pairs with IoU >= `iou`, highest IoU first."""
    scored = [(compute_box_iou(p, r), i, j) for i, p in enumerate(preds) for j, r in enumerate(refs)]
    used_p, used_r, pairs = set(), set(), []
    for score, i, j in sorted(scored, reverse=True):
        if score < iou:
            break
        if i not in used_p and j not in used_r:
            used_p.add(i)
            used_r.add(j)
            pairs.append((i, j))
    return pairs


def detector_recall(pred_boxes: Sequence[Sequence[Box]], ref_boxes: Sequence[Sequence[Box]],
                    iou: float = 0.5, min_h: float = 40) -> float:
    """Share of reference boxes at least `min_h` tall that a prediction covers (1.0 if there are none)."""
    if len(pred_boxes) != len(ref_boxes):
        raise ValueError(f"frame counts differ: {len(pred_boxes)} predicted, {len(ref_boxes)} reference")
    total = matched = 0
    for preds, refs in zip(pred_boxes, ref_boxes):
        refs = [r for r in refs if r[3] - r[1] >= min_h]
        total += len(refs)
        matched += len(_greedy_pairs(preds, refs, iou))
    return matched / total if total else 1.0


def id_switches(tracks_by_frame: Sequence[Sequence[tuple[int, Box]]],
                ref_tracks_by_frame: Sequence[Sequence[tuple[int, Box]]], iou: float = 0.5) -> int:
    """Times a reference track is matched to a different predicted ID than at its previous match."""
    if len(tracks_by_frame) != len(ref_tracks_by_frame):
        raise ValueError("frame counts differ")
    last: dict[int, int] = {}
    switches = 0
    for preds, refs in zip(tracks_by_frame, ref_tracks_by_frame):
        for i, j in _greedy_pairs([b for _, b in preds], [b for _, b in refs], iou):
            pid, rid = preds[i][0], refs[j][0]
            if rid in last and last[rid] != pid:
                switches += 1
            last[rid] = pid
    return switches


ALIASES = {"collision_ttc": "collision"}


def _kind(text: str) -> str:
    text = str(text).strip().lower()
    return ALIASES.get(text, text)


def evaluate(gt: dict, incidents: list[dict], tolerance_sec: float = 1.0) -> dict[str, Any]:
    """Match predicted incidents to labelled events and score them.

    A prediction matches an unmatched event of the same type when their starts are within
    `tolerance_sec` or their intervals overlap. Pairs are taken greedily, smallest start error first.
    """
    events = list(gt.get("events", []))
    candidates = []
    for i, p in enumerate(incidents):
        for j, e in enumerate(events):
            if _kind(p["type"]) != _kind(e["type"]):
                continue
            error = abs(p["start_sec"] - e["start_sec"])
            overlap = p["start_sec"] <= e["end_sec"] and e["start_sec"] <= p["end_sec"]
            if error <= tolerance_sec or overlap:
                candidates.append((error, i, j))
    used_p, used_e, pairs = set(), set(), []
    for _, i, j in sorted(candidates):
        if i not in used_p and j not in used_e:
            used_p.add(i)
            used_e.add(j)
            pairs.append((i, j))
    matched = len(pairs)
    precision = matched / len(incidents) if incidents else 1.0
    recall = matched / len(events) if events else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    def mean(key: str) -> float | None:
        if not pairs:
            return None
        return sum(abs(incidents[i][key] - events[j][key]) for i, j in pairs) / matched

    return {"precision": precision, "recall": recall, "f1": f1,
            "mean_start_error_sec": mean("start_sec"), "mean_end_error_sec": mean("end_sec"),
            "matched": matched, "false_positives": len(incidents) - matched, "missed": len(events) - matched}


def load_incidents(run_dir: str | Path) -> list[dict]:
    """Incidents of a finished run (its incidents.json) in the form `evaluate` takes."""
    rows = json.loads((Path(run_dir) / "incidents.json").read_text(encoding="utf-8"))
    return [{"type": r["verdict"]["anomaly_type"], "start_sec": r["start_sec"], "end_sec": r["end_sec"]}
            for r in rows]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Score a run's incidents against labelled events.")
    p.add_argument("--gt", required=True, help="ground-truth JSON file")
    p.add_argument("--run", required=True, help="run folder holding incidents.json")
    p.add_argument("--tolerance", type=float, default=1.0, help="start-time tolerance in seconds")
    ns = p.parse_args(argv)
    gt = json.loads(Path(ns.gt).read_text(encoding="utf-8"))
    print(json.dumps(evaluate(gt, load_incidents(ns.run), ns.tolerance), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
