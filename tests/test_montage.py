"""Montage builders: 2x2 timestamped grids, verify montages with zoom tiles, side-by-side matches."""

import numpy as np
import pytest

from qwerty.montage import build_montage, build_side_by_side, build_verify_montage, pick_evenly
from qwerty.video_source import TimedFrame

GREEN = (0, 255, 0)


def tf(i, t=None, size=(480, 640), value=90, orig_size=None):
    return TimedFrame(np.full((*size, 3), value, np.uint8), i / 30 if t is None else t, i, orig_size=orig_size)


def target_frame(i, bbox, size=(480, 640), t=None):
    """Grey frame with a white target rectangle at `bbox` (frame coordinates)."""
    f = tf(i, t=t, size=size)
    x1, y1, x2, y2 = map(int, bbox)
    f.frame[y1:y2, x1:x2] = 255
    return f


def tiles(img):
    h, w = img.shape[0] // 2, img.shape[1] // 2
    return [img[:h, :w], img[:h, w:], img[h:, :w], img[h:, w:]]


def test_montage_is_2x2_and_bounded():
    img = build_montage([tf(i) for i in range(4)])
    assert img.shape[0] <= 1024 and img.shape[1] <= 1024 and img.shape[2] == 3
    assert img.dtype == np.uint8
    assert img.shape == (768, 1024, 3)  # 640x480 frames -> 512x384 tiles


def test_montage_labels_are_burned_in():
    img = build_montage([tf(i, t=61.25) for i in range(2)])
    t1, t2, t3, t4 = tiles(img)
    for t in (t1, t2):
        corner = t[:40, :200]
        assert (corner != 90).any()  # number + [01:01.250] over a flat grey frame
        assert (t[200:, 300:] == 90).all()  # rest of the frame untouched
    for t in (t3, t4):  # unused tiles: black with a "no frame" label
        assert (t[:40, :200] != 0).any()  # tile number
        assert (t[150:250, 150:350] != 0).any()
        assert (t[300:, :100] == 0).all()


def test_timestamp_format():
    from qwerty.montage import format_ts
    assert format_ts(61.25) == "[01:01.250]" and format_ts(0.0) == "[00:00.000]"
    assert format_ts(3725.5) == "[62:05.500]"


def test_boxes_scaled_to_tile():
    frame = tf(0, size=(540, 960), orig_size=(1920, 1080))
    img = build_montage([frame], boxes=[[([1800, 900, 1900, 1000], "car")]])
    t1 = tiles(img)[0]
    assert t1.shape[:2] == (288, 512)
    green = np.argwhere((t1 == GREEN).all(axis=2))
    assert len(green) > 0
    ys, xs = green[:, 0], green[:, 1]
    # 512/1920 = 0.2667 -> (480, 240, 506.7, 266.7); the label sits just above the box
    assert xs.min() >= 476 and ys.max() <= 271 and ys.min() >= 215
    top = xs[(ys >= 238) & (ys <= 242)]
    bottom = xs[(ys >= 265) & (ys <= 269)]
    assert len(top) > 15 and len(bottom) > 15 and bottom.min() <= 484 and bottom.max() >= 503


def test_box_list_shorter_than_frames_is_fine():
    img = build_montage([tf(0), tf(1), tf(2)], boxes=[[([10, 10, 50, 50], "a")]])
    assert img.shape == (768, 1024, 3)


def test_verify_montage_has_zoom_tiles():
    bbox = [300, 220, 340, 260]
    strip = [tf(0, t=0.0), target_frame(15, bbox, t=0.5), target_frame(30, [310, 225, 350, 265], t=1.0)]
    img, used = build_verify_montage(strip, bbox, "collision")
    assert [u.frame_idx for u in used] == [0, 15, 15, 30]
    t1, t2, t3, t4 = tiles(img)
    assert not np.array_equal(t3, t2) and not np.array_equal(t4, t2)
    # tile 2 is the full frame with a green target box drawn on it
    assert (t2 == GREEN).all(axis=2).any()
    # tile 3 zooms on the target: the white region is large and centred
    white = np.argwhere((t3 >= 250).all(axis=2))
    assert len(white) > 0.15 * t3.shape[0] * t3.shape[1]
    cy, cx = white.mean(axis=0)
    assert abs(cy - t3.shape[0] / 2) < 0.1 * t3.shape[0] and abs(cx - t3.shape[1] / 2) < 0.1 * t3.shape[1]
    # tile 4 is the zoom crop of "after" at the same place
    assert (t4 >= 250).all(axis=2).sum() > 0.1 * t4.shape[0] * t4.shape[1]


def test_verify_zoom_keeps_target_centred_at_frame_edge():
    bbox = [600, 440, 640, 480]  # touches the bottom-right corner
    strip = [tf(0), target_frame(1, bbox), target_frame(2, bbox)]
    img, _ = build_verify_montage(strip, bbox, "x")
    t3 = tiles(img)[2]
    white = np.argwhere((t3 >= 250).all(axis=2))
    cy, cx = white.mean(axis=0)
    assert abs(cy - t3.shape[0] / 2) < 0.1 * t3.shape[0] and abs(cx - t3.shape[1] / 2) < 0.1 * t3.shape[1]


def test_verify_bbox_uses_original_coordinates():
    # The strip copy is half-size; the target bbox is in original 1280x960 coordinates.
    small_box = [300, 220, 340, 260]
    strip = [tf(0, orig_size=(1280, 960)), target_frame(1, small_box), target_frame(2, small_box)]
    for f in strip:
        f.orig_size = (1280, 960)
    img, _ = build_verify_montage(strip, [600, 440, 680, 520], "x")
    t3 = tiles(img)[2]
    white = np.argwhere((t3 >= 250).all(axis=2))
    cy, cx = white.mean(axis=0)
    assert abs(cy - t3.shape[0] / 2) < 0.1 * t3.shape[0] and abs(cx - t3.shape[1] / 2) < 0.1 * t3.shape[1]


def test_inputs_not_mutated():
    strip = [tf(0), target_frame(1, [300, 220, 340, 260]), tf(2)]
    before = [f.frame.copy() for f in strip]
    build_montage(strip, boxes=[[([0, 0, 100, 100], "a")]] * 3)
    build_verify_montage(strip, [300, 220, 340, 260], "x")
    ref = np.full((200, 100, 3), 30, np.uint8)
    ref_before = ref.copy()
    build_side_by_side(ref, strip[1], [300, 220, 340, 260])
    assert all(np.array_equal(a, f.frame) for a, f in zip(before, strip))
    assert np.array_equal(ref, ref_before)


def test_side_by_side_layout():
    ref = np.full((200, 100, 3), 30, np.uint8)
    img = build_side_by_side(ref, tf(0), [300, 220, 340, 260])
    assert img.shape[2] == 3 and max(img.shape[:2]) <= 1024
    left, right = img[:, : img.shape[1] // 2], img[:, img.shape[1] // 2:]
    assert (left == 30).any() and not (left == 90).any()
    assert (right == GREEN).all(axis=2).any() and (right == 90).any()


def test_pick_evenly_spans_window():
    assert [p.frame_idx for p in pick_evenly([tf(i, t=i / 30) for i in range(90)], 4)] == [0, 30, 59, 89]


def test_pick_evenly_short_inputs():
    assert [p.frame_idx for p in pick_evenly([tf(i) for i in range(3)], 4)] == [0, 1, 2]
    assert pick_evenly([], 4) == []
    assert [p.frame_idx for p in pick_evenly([tf(i) for i in range(9)], 1)] == [0]


def test_three_frame_strip_supported():
    strip = [tf(0, t=0.0), target_frame(1, [300, 220, 340, 260], t=0.5), tf(2, t=1.0)]
    img = build_montage(strip)
    assert img.shape == (768, 1024, 3)
    assert (tiles(img)[3][150:250, 150:350] != 0).any()  # 4th tile says "no frame"
    img2, used = build_verify_montage(strip[:2], [300, 220, 340, 260], "x")
    assert img2.shape == (768, 1024, 3) and [u.frame_idx for u in used] == [0, 1, 1, 1]


def test_empty_montage_rejected():
    with pytest.raises(ValueError):
        build_montage([])
    with pytest.raises(ValueError):
        build_montage([tf(i) for i in range(5)])
