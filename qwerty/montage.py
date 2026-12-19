"""Timestamped image montages for VLM verification and scanning.

Every builder draws on copies: input frames and reference images are never
modified. Boxes are given in original-frame coordinates; a frame that is a
downscaled copy carries ``orig_size`` (width, height) so boxes still land on
the right pixels.
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from qwerty.video_source import TimedFrame

__all__ = ["build_montage", "build_verify_montage", "build_side_by_side", "pick_evenly", "format_ts"]

BOX_COLOR = (0, 255, 0)
TEXT_COLOR = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX
ZOOM_PAD = 0.5  # crop margin on each side, as a fraction of the box size
MIN_CROP_PX = 64  # smallest zoom crop, in frame pixels


def format_ts(t_sec: float) -> str:
    ms_total = int(round(max(0.0, float(t_sec)) * 1000))
    minutes, rem = divmod(ms_total, 60_000)
    sec, ms = divmod(rem, 1000)
    return f"[{minutes:02d}:{sec:02d}.{ms:03d}]"


def pick_evenly(frames: Sequence[TimedFrame], n: int = 4) -> list[TimedFrame]:
    frames = list(frames)
    if n <= 0 or not frames:
        return []
    if len(frames) <= n:
        return frames
    if n == 1:
        return [frames[0]]
    last = len(frames) - 1
    return [frames[int(round(i * last / (n - 1)))] for i in range(n)]


# -- geometry -------------------------------------------------------------

def _tile_size(frame: np.ndarray, long_side: int) -> tuple[int, int]:
    h, w = frame.shape[:2]
    s = long_side / max(h, w)
    return max(1, int(round(w * s))), max(1, int(round(h * s)))


def _orig_scale(tf: TimedFrame) -> float:
    """Factor from original-frame coordinates to this frame's pixel coordinates."""
    if tf.orig_size:
        return tf.frame.shape[1] / float(tf.orig_size[0])
    return 1.0


def _fit(img: np.ndarray, tw: int, th: int) -> tuple[np.ndarray, float, int, int]:
    """Letterbox `img` into a black tw x th tile; returns (tile, scale, x_off, y_off)."""
    h, w = img.shape[:2]
    s = min(tw / w, th / h)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    tile = np.zeros((th, tw, 3), np.uint8)
    x0, y0 = (tw - nw) // 2, (th - nh) // 2
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    tile[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh), interpolation=interp)
    return tile, s, x0, y0


# -- drawing --------------------------------------------------------------

def _label(tile: np.ndarray, text: str, x: int, y: int, color=TEXT_COLOR, scale=0.5) -> None:
    """Text with a filled black backing box; (x, y) is the top-left corner."""
    (tw, th), base = cv2.getTextSize(text, FONT, scale, 1)
    h, w = tile.shape[:2]
    x = int(min(max(0, x), max(0, w - tw - 4)))
    y = int(min(max(0, y), max(0, h - th - base - 4)))
    cv2.rectangle(tile, (x, y), (x + tw + 4, y + th + base + 4), (0, 0, 0), -1)
    cv2.putText(tile, text, (x + 2, y + th + 2), FONT, scale, color, 1, cv2.LINE_AA)


def _draw_box(tile: np.ndarray, box, label: str | None) -> None:
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    cv2.rectangle(tile, (x1, y1), (x2, y2), BOX_COLOR, 2)
    if label:
        (_, th), base = cv2.getTextSize(label, FONT, 0.45, 1)
        ty = y1 - th - base - 6
        if ty < 0:
            ty = y2 + 3
        _label(tile, label, x1, ty, BOX_COLOR, 0.45)


def _header(tile: np.ndarray, number: int, t_sec: float | None, extra: str = "") -> None:
    text = f"{number}" if t_sec is None else f"{number} {format_ts(t_sec)}"
    if extra:
        text = f"{text} {extra}"
    _label(tile, text, 0, 0)


def _frame_tile(tf: TimedFrame, tw: int, th: int, boxes=None) -> np.ndarray:
    tile, s, x0, y0 = _fit(tf.frame, tw, th)
    k = s * _orig_scale(tf)
    for box, lab in boxes or []:
        _draw_box(tile, [box[0] * k + x0, box[1] * k + y0, box[2] * k + x0, box[3] * k + y0], lab)
    return tile


def _empty_tile(tw: int, th: int) -> np.ndarray:
    tile = np.zeros((th, tw, 3), np.uint8)
    (w, h), _ = cv2.getTextSize("no frame", FONT, 0.8, 2)
    cv2.putText(tile, "no frame", ((tw - w) // 2, (th + h) // 2), FONT, 0.8, (160, 160, 160), 2, cv2.LINE_AA)
    return tile


def _grid(tiles: list[np.ndarray]) -> np.ndarray:
    top = np.hstack(tiles[:2])
    bottom = np.hstack(tiles[2:4])
    return np.vstack([top, bottom])


def _zoom_tile(tf: TimedFrame, bbox, tw: int, th: int) -> np.ndarray:
    """Crop around `bbox` (original coordinates), padded, at the tile's aspect; target centred."""
    k = _orig_scale(tf)
    x1, y1, x2, y2 = (float(v) * k for v in bbox)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    cw = max((x2 - x1) * (1 + 2 * ZOOM_PAD), MIN_CROP_PX)
    ch = max((y2 - y1) * (1 + 2 * ZOOM_PAD), MIN_CROP_PX)
    aspect = tw / th
    if cw / ch < aspect:
        cw = ch * aspect
    else:
        ch = cw / aspect
    left, top = int(round(cx - cw / 2)), int(round(cy - ch / 2))
    right, bottom = left + int(round(cw)), top + int(round(ch))
    h, w = tf.frame.shape[:2]
    pad = [max(0, -top), max(0, bottom - h), max(0, -left), max(0, right - w)]
    src = tf.frame[max(0, top):min(h, bottom), max(0, left):min(w, right)]
    if src.size == 0:
        return np.zeros((th, tw, 3), np.uint8)
    if any(pad):
        src = cv2.copyMakeBorder(src, *pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return cv2.resize(src, (tw, th), interpolation=cv2.INTER_LINEAR)


# -- public builders ------------------------------------------------------

def build_montage(frames: list[TimedFrame], boxes: list[list[tuple[list[float], str]]] | None = None,
                  tile_long_side: int = 512) -> np.ndarray:
    if not 1 <= len(frames) <= 4:
        raise ValueError(f"build_montage takes 1-4 frames, got {len(frames)}")
    tw, th = _tile_size(frames[0].frame, tile_long_side)
    boxes = list(boxes or [])
    tiles = []
    for i in range(4):
        if i < len(frames):
            tile = _frame_tile(frames[i], tw, th, boxes[i] if i < len(boxes) else None)
            _header(tile, i + 1, frames[i].t_sec)
        else:
            tile = _empty_tile(tw, th)
            _header(tile, i + 1, None)
        tiles.append(tile)
    return _grid(tiles)


def build_verify_montage(strip: list[TimedFrame], target_bbox: list[float], label: str,
                         tile_long_side: int = 512) -> tuple[np.ndarray, list[TimedFrame]]:
    if not strip:
        raise ValueError("build_verify_montage needs at least one frame")
    before, during, after = strip[0], strip[min(1, len(strip) - 1)], strip[-1]
    tw, th = _tile_size(during.frame, tile_long_side)
    t1 = _frame_tile(before, tw, th)
    _header(t1, 1, before.t_sec, "before")
    t2 = _frame_tile(during, tw, th, [(target_bbox, label)])
    _header(t2, 2, during.t_sec, "during")
    t3 = _zoom_tile(during, target_bbox, tw, th)
    _header(t3, 3, during.t_sec, "zoom")
    t4 = _zoom_tile(after, target_bbox, tw, th)
    _header(t4, 4, after.t_sec, "zoom after")
    return _grid([t1, t2, t3, t4]), [before, during, during, after]


def build_side_by_side(reference: np.ndarray, context: TimedFrame, bbox: list[float],
                       tile_long_side: int = 512) -> np.ndarray:
    tw, th = _tile_size(context.frame, tile_long_side)
    left, _, _, _ = _fit(reference, tw, th)
    _label(left, "REFERENCE", 0, 0)
    right = _frame_tile(context, tw, th, [(bbox, "TARGET")])
    _header(right, 2, context.t_sec)
    return np.hstack([left, right])
