"""IdStitcher: a new ByteTrack ID takes over the stable ID of a recently lost track it overlaps."""

from __future__ import annotations

from qwerty.tracking.stitcher import IdStitcher

BOX = [100.0, 100.0, 150.0, 200.0]


def det(track_id, bbox=BOX, class_name="person"):
    return {"track_id": track_id, "bbox": list(bbox), "class_name": class_name, "class_id": 0, "score": 0.9}


def ids(out):
    return [d["track_id"] for d in out]


def shifted(box, dx):
    return [box[0] + dx, box[1], box[2] + dx, box[3]]


def seen_then_lost(s, track_id=1, fps=30, frames=5, **kw):
    for f in range(frames):
        out = s.map(f / fps, [det(track_id, **kw)])
    return out[0]["track_id"], (frames - 1) / fps


def test_relinks_after_occlusion():
    s = IdStitcher()
    stable, _ = seen_then_lost(s)
    s.map(8 / 30, [])
    assert ids(s.map(12 / 30, [det(9, shifted(BOX, 4))])) == [stable]
    assert ids(s.map(13 / 30, [det(9, shifted(BOX, 5))])) == [stable]


def test_input_is_not_modified():
    d = det(7)
    out = IdStitcher().map(0.0, [d])
    assert d["track_id"] == 7 and out[0] is not d
    assert out[0]["bbox"] == d["bbox"] and out[0]["class_name"] == "person"


def test_does_not_relink_other_class():
    s = IdStitcher()
    stable, t = seen_then_lost(s, class_name="car")
    assert ids(s.map(t + 0.2, [det(9, class_name="person")])) != [stable]


def test_does_not_relink_below_iou_threshold():
    s = IdStitcher()
    stable, t = seen_then_lost(s)
    # IoU 1/9 with every stored box.
    assert ids(s.map(t + 0.2, [det(9, shifted(BOX, 40))])) != [stable]


def test_matches_against_older_boxes():
    s = IdStitcher()
    for f in range(4):
        stable = ids(s.map(f / 30, [det(1, shifted(BOX, 20 * f))]))[0]
    # Back where the track was three boxes ago: only history can match this.
    assert ids(s.map(10 / 30, [det(9, BOX)])) == [stable]


def test_gap_is_in_seconds():
    for gap, relinks in ((1.2, True), (1.8, False)):
        s = IdStitcher()
        stable, t = seen_then_lost(s, fps=60)
        assert (ids(s.map(t + gap, [det(9)])) == [stable]) is relinks, gap


def test_two_new_ids_cannot_take_same_old_id():
    s = IdStitcher()
    stable, t = seen_then_lost(s)
    out = ids(s.map(t + 0.2, [det(8, shifted(BOX, 10)), det(9, shifted(BOX, 2))]))
    assert out[1] == stable  # the better overlap wins
    assert out[0] != stable


def test_present_track_cannot_be_taken_over():
    s = IdStitcher()
    stable, t = seen_then_lost(s)
    out = ids(s.map(t + 1 / 30, [det(9, BOX), det(1, BOX)]))
    assert out[1] == stable and out[0] != stable


def test_old_id_returning_after_takeover_gets_no_duplicate():
    s = IdStitcher()
    stable, t = seen_then_lost(s)
    assert ids(s.map(t + 0.2, [det(9)])) == [stable]
    out = ids(s.map(t + 0.3, [det(1, shifted(BOX, 300)), det(9)]))
    assert out[1] == stable and out[0] != stable


def test_duplicate_raw_id_in_a_frame_is_dropped():
    out = IdStitcher().map(0.0, [det(1), det(1, shifted(BOX, 300))])
    assert len(out) == 1 and out[0]["bbox"] == BOX


def test_new_ids_are_distinct():
    s = IdStitcher()
    out = ids(s.map(0.0, [det(4), det(5, shifted(BOX, 300))]))
    assert len(set(out)) == 2


def test_stitcher_prunes():
    s = IdStitcher()
    for f in range(10_000):
        # Three objects whose ByteTrack ID changes on every frame.
        out = s.map(f / 30, [det(3 * f + k, shifted(BOX, 300 * k)) for k in range(3)])
    assert sorted(ids(out)) == [1, 2, 3]
    assert len(s._tracks) == 3 and len(s._stable_of) == 3
    s.map(10_000 / 30 + 2.0, [])
    assert not s._tracks and not s._stable_of


def test_reset():
    s = IdStitcher()
    seen_then_lost(s)
    s.reset()
    assert not s._tracks and not s._stable_of
    assert ids(s.map(0.0, [det(50)])) == [1]


def test_old_boxes_count_for_less():
    s = IdStitcher()
    stable = ids(s.map(0.0, [det(1)]))[0]
    for f in range(1, 11):
        s.map(f / 30, [det(1, shifted(BOX, 300))])
    # A perfect match ten boxes back decays below the threshold (0.88 ** 10 < 0.30).
    assert ids(s.map(12 / 30, [det(9)])) != [stable]
