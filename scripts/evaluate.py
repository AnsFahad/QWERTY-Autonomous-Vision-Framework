"""Evaluation metrics: detector recall and ID switches against reference boxes.

Boxes are [x1, y1, x2, y2] in pixels. Per-frame inputs are lists with one entry per frame.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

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
