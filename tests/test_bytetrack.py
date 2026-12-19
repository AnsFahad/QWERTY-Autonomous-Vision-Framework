"""BufferedByteTracker: ByteTrack for fast objects with low open-vocabulary scores."""

from __future__ import annotations

import numpy as np
import pytest

from qwerty.tracking.bytetrack import BufferedByteTracker

BOX = [100.0, 100.0, 140.0, 140.0]


def dets(*rows):
    return np.array([list(box) + [score, cls] for box, score, cls in rows], np.float32).reshape(-1, 6)


def down(box, dy):
    return [box[0], box[1] + dy, box[2], box[3] + dy]


def run(tracker, frames):
    return [tracker.update(dets(*f)) for f in frames]


def test_first_frame_tracks_are_reported_with_the_detection_box():
    [out] = run(BufferedByteTracker(), [[(BOX, 0.6, 1)]])
    [(tid, box, score, cls)] = out
    assert box == BOX and score == pytest.approx(0.6) and cls == 1 and isinstance(tid, int)


def test_fast_object_keeps_its_id():
    # 32 px steps on a 40 px box: IoU 0.11 between frames, below ByteTrack's own match threshold.
    frames = [[(down(BOX, 32 * i), 0.6, 1)] for i in range(4)]
    plain = run(BufferedByteTracker(buffer_scale=0.0), frames)
    buffered = run(BufferedByteTracker(buffer_scale=0.5), frames)
    assert plain[1] == []
    ids = {out[0][0] for out in buffered}
    assert all(len(out) == 1 for out in buffered) and len(ids) == 1
    assert buffered[3][0][1] == down(BOX, 96)


def test_low_scores_are_not_fused_into_the_match():
    # IoU 0.43 between frames; fused with a 0.3 score it would fall below the threshold.
    frames = [[(down(BOX, 16 * i), 0.3, 1)] for i in range(3)]
    out = run(BufferedByteTracker(buffer_scale=0.0), frames)
    assert all(len(o) == 1 for o in out) and len({o[0][0] for o in out}) == 1


def test_low_score_detection_continues_a_track():
    out = run(BufferedByteTracker(), [[(BOX, 0.6, 1)], [(down(BOX, 4), 0.15, 1)]])
    assert len(out[1]) == 1 and out[1][0][0] == out[0][0][0]
    assert out[1][0][1] == down(BOX, 4) and out[1][0][2] == pytest.approx(0.15)


def test_low_score_detection_never_starts_a_track():
    assert run(BufferedByteTracker(), [[(BOX, 0.15, 1)], [(BOX, 0.15, 1)]]) == [[], []]


def test_later_track_is_reported_from_its_second_match():
    far = [400.0, 400.0, 440.0, 440.0]
    out = run(BufferedByteTracker(), [[(BOX, 0.6, 1)], [(BOX, 0.6, 1), (far, 0.6, 1)],
                                      [(BOX, 0.6, 1), (far, 0.6, 1)]])
    assert [b for _, b, _, _ in out[1]] == [BOX]
    assert sorted(b for _, b, _, _ in out[2]) == sorted([BOX, far])


def test_boxes_follow_their_own_detections():
    a, b = BOX, [300.0, 100.0, 340.0, 140.0]
    out = run(BufferedByteTracker(), [[(a, 0.6, 1), (b, 0.2, 0)], [(b, 0.6, 0), (a, 0.6, 1)],
                                      [(down(a, 4), 0.18, 1), (down(b, 4), 0.6, 0)]])
    by_id = {tid: (box, cls) for tid, box, _, cls in out[2]}
    first = {tid: box for tid, box, _, _ in out[0]}
    [aid] = [tid for tid, box in first.items() if box == a]
    assert by_id[aid] == (down(a, 4), 1)
    assert (down(b, 4), 0) in by_id.values()


def test_empty_frame_and_reset():
    t = BufferedByteTracker()
    first = t.update(dets((BOX, 0.6, 1)))[0][0]
    assert t.update(np.zeros((0, 6), np.float32)) == []
    t.reset()
    assert t.update(dets((BOX, 0.6, 1)))[0][0] == first


def test_lost_track_found_again_reports_the_new_detection_box():
    t = BufferedByteTracker()
    [(tid, _, _, _)] = t.update(dets((BOX, 0.6, 1)))
    t.update(dets((BOX, 0.6, 1)))
    assert t.update(np.zeros((0, 6), np.float32)) == []
    [(again, box, _, _)] = t.update(dets((down(BOX, 6), 0.6, 1)))
    assert again == tid and box == down(BOX, 6)
