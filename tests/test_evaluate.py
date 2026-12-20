"""Tracking metrics: detector recall and ID switches against reference boxes."""

from __future__ import annotations

import json

import cv2
import pytest

from scripts.evaluate import detector_recall, evaluate, id_switches, load_incidents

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


GT = {"video": "synthetic_collision.mp4", "events": [{"type": "collision", "start_sec": 4.53, "end_sec": 5.5}]}


def pred(start, end=None, kind="collision"):
    return {"type": kind, "start_sec": start, "end_sec": start + 1.0 if end is None else end}


def test_perfect_prediction():
    r = evaluate(GT, [pred(4.6)])
    assert r["f1"] == 1.0 and r["precision"] == 1.0 and r["recall"] == 1.0
    assert r["matched"] == 1 and r["false_positives"] == 0 and r["missed"] == 0
    assert r["mean_start_error_sec"] == pytest.approx(0.07) and r["mean_end_error_sec"] == pytest.approx(0.1)


def test_false_positive_and_miss():
    gt = {"video": "v", "events": [{"type": "collision", "start_sec": 1.0, "end_sec": 2.0},
                                   {"type": "collision", "start_sec": 20.0, "end_sec": 21.0}]}
    r = evaluate(gt, [pred(1.1), pred(10.0)])
    assert r["precision"] == 0.5 and r["recall"] == 0.5 and r["f1"] == 0.5
    assert r["false_positives"] == 1 and r["missed"] == 1


def test_tolerance_respected():
    assert evaluate(GT, [pred(5.73, 6.5)], tolerance_sec=1.0)["matched"] == 0  # 1.2 s late, no overlap
    assert evaluate(GT, [pred(5.4, 6.5)], tolerance_sec=0.5)["matched"] == 1  # late but overlapping


def test_type_must_match_and_collision_ttc_is_collision():
    assert evaluate(GT, [pred(4.6, kind="fight")])["matched"] == 0
    assert evaluate(GT, [pred(4.6, kind="Collision_TTC")])["matched"] == 1


def test_greedy_by_smallest_start_error():
    r = evaluate(GT, [pred(5.2), pred(4.6)])
    assert r["matched"] == 1 and r["false_positives"] == 1 and r["mean_start_error_sec"] == pytest.approx(0.07)


def test_empty_cases():
    assert evaluate({"video": "v", "events": []}, [])["f1"] == 1.0
    r = evaluate({"video": "v", "events": []}, [pred(1.0)])
    assert r["precision"] == 0.0 and r["false_positives"] == 1 and r["mean_start_error_sec"] is None


def test_load_incidents_reads_run_reports(tmp_path):
    inc = {"verdict": {"anomaly_type": "collision", "mode": "fast_rule"}, "start_sec": 4.6, "end_sec": 8.4}
    (tmp_path / "incidents.json").write_text(json.dumps([inc]), encoding="utf-8")
    assert load_incidents(tmp_path) == [{"type": "collision", "start_sec": 4.6, "end_sec": 8.4}]


def test_make_eval_clips_writes_clip_and_ground_truth(tmp_path):
    from scripts.make_eval_clips import make_synthetic_collision

    video, gt = make_synthetic_collision(tmp_path, frames=40)
    cap = cv2.VideoCapture(str(video))
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 40
    data = json.loads(gt.read_text(encoding="utf-8"))
    assert data == {"video": "synthetic_collision.mp4",
                    "events": [{"type": "collision", "start_sec": 136 / 30, "end_sec": 165 / 30}]}


def test_synthetic_clip_is_the_same_every_time(tmp_path):
    """The feed adds sensor noise; unseeded, every run scored a different clip."""
    import numpy as np

    from scripts.make_eval_clips import make_synthetic_collision

    def decoded(name):
        cap = cv2.VideoCapture(str(make_synthetic_collision(tmp_path / name, frames=10)[0]))
        frames = []
        while (read := cap.read())[0]:
            frames.append(read[1])
        cap.release()
        return np.stack(frames)

    np.random.seed(123)
    expected_next = np.random.rand()
    np.random.seed(123)
    first = decoded("a")
    assert np.random.rand() == expected_next  # the caller's random state is left alone
    assert np.array_equal(first, decoded("b"))
