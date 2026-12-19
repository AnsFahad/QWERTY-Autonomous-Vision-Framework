"""Tracking metrics: detector recall and ID switches against reference boxes."""

from __future__ import annotations

import pytest

from scripts.evaluate import detector_recall, id_switches

A = [0.0, 0.0, 50.0, 100.0]
B = [200.0, 0.0, 250.0, 100.0]


def moved(box, dx):
    return [box[0] + dx, box[1], box[2] + dx, box[3]]


def test_detector_recall_counts_matched_reference_boxes():
    assert detector_recall([[A, B]], [[A, B]]) == 1.0
    assert detector_recall([[A]], [[A, B]]) == 0.5
    assert detector_recall([[], [A]], [[A], [A]]) == 0.5


def test_detector_recall_iou_threshold():
    assert detector_recall([[moved(A, 10)]], [[A]]) == 1.0  # IoU 0.67
    assert detector_recall([[moved(A, 25)]], [[A]]) == 0.0  # IoU 0.33


def test_detector_recall_one_prediction_per_reference():
    assert detector_recall([[A]], [[A, moved(A, 1)]]) == 0.5


def test_detector_recall_ignores_short_reference_boxes():
    short = [0.0, 0.0, 50.0, 30.0]
    assert detector_recall([[]], [[short]]) == 1.0
    assert detector_recall([[]], [[short, A]]) == 0.0


def test_detector_recall_frame_count_must_match():
    with pytest.raises(ValueError):
        detector_recall([[A]], [[A], [A]])


def test_id_switches():
    ref = [[(1, A)]] * 4
    assert id_switches([[(7, A)]] * 4, ref) == 0
    assert id_switches([[(7, A)], [(7, A)], [(8, A)], [(8, A)]], ref) == 1
    assert id_switches([[(7, A)], [(8, A)], [(7, A)], [(7, A)]], ref) == 2


def test_id_switches_ignore_gaps_and_unmatched():
    ref = [[(1, A)]] * 4
    assert id_switches([[(7, A)], [], [(7, moved(A, 300))], [(7, A)]], ref) == 0


def test_id_switches_are_counted_per_reference_track():
    ref = [[(1, A), (2, B)]] * 2
    assert id_switches([[(7, A), (8, B)], [(8, A), (7, B)]], ref) == 2
