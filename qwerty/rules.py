"""Deterministic fast rules evaluated on every processed frame.

Rules use box-height-normalised pixel geometry so they work for dashcam and CCTV footage alike.
Metric depth is used only by the dashcam collision rule (the v1 CarCollisionDetector).
Spatial rules consider only tracks measured in the current frame; absence checks treat a track
lost for up to 1.0 s as still present.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from statistics import median
from typing import Any

from qwerty.anomaly.detector import AnomalyDetector
from qwerty.collision.collision_detector import CarCollisionDetector
from qwerty.schemas import DetectionPlan, FastRule
from qwerty.tracking.tracker import compute_box_iou

CORE_VEHICLE_NAMES = ("car", "truck", "bus", "motorcycle", "bicycle")  # what the detector finds most reliably
# Detector classes that count as vehicles; compiled plans often name synonyms such as "suv" or "vehicle".
VEHICLE_NAMES = CORE_VEHICLE_NAMES + ("vehicle", "suv", "van", "pickup truck", "pickup", "sedan", "taxi", "jeep",
                                      "minivan", "lorry", "motorbike", "scooter")
# Detector classes that are a person; compiled plans may name people in other words.
PERSON_NAMES = frozenset({"person", "people", "man", "woman", "men", "women", "child", "children", "kid", "boy",
                          "girl", "adult", "pedestrian", "human", "worker", "player"})
EPS = 1e-6


def is_person(class_name: str | None) -> bool:
    return (class_name or "").strip().lower() in PERSON_NAMES

DEFAULT_THRESHOLD = {"missing_attribute": 0.2, "proximity_interaction": 0.6, "rapid_velocity_spike": 2.5}
DEFAULT_MIN_DURATION = {
    "collision_ttc": 0.0, "object_presence": 0.5, "object_absence": 5.0, "missing_attribute": 1.0,
    "proximity_interaction": 1.0, "dwell_time": 10.0, "rapid_velocity_spike": 0.0, "zone_entry": 0.0,
    "abandoned_object": 15.0,
}

GAP_TOLERANCE_SEC = 0.2
LOST_PRESENT_SEC = 1.0  # a lost track still counts as present for absence checks
STATE_PRUNE_SEC = 1.0

MISSING_ATTR_MIN_H = 96.0
MISSING_ATTR_WINDOW_SEC = 1.5
MISSING_ATTR_MIN_FRAMES = 10
HEAD_SIDE_MARGIN = 0.15
HEAD_TOP_FRACTION = {"dashcam": 0.30, "cctv": 0.50}

PROXIMITY_MIN_AGE_SEC = 0.5
PROXIMITY_MAX_PAIRS = 3
PROXIMITY_CROWD = 6
# Two people must show some movement to count as interacting: on real clips, still people measured 0.00
# box heights of movement per second, walking 0.36-0.61, fighting 0.26-0.44.
PROXIMITY_MOTION_WINDOW_SEC = 1.0
PROXIMITY_MIN_MOTION = 0.05  # box heights (centre shift or height change) over the window

ABANDON_LOOKBACK_SEC = 3.0
ABANDON_LOOKBACK_SLACK_SEC = 0.25
ABANDON_STILL_FRACTION = 0.15
ABANDON_OWNER_RADIUS = 2.0
MEDIAN_WINDOW_SEC = 0.5

SATURATED_DEPTH_SHARE = 0.9  # dashcam collisions: share of the depth range from which a depth is clipped
CCTV_CONTACT_IOU = 0.18
CCTV_SUSTAIN_IOU = 0.10
CCTV_CLOSING_BH_PER_SEC = 1.0
CCTV_DROP_FRACTION = 0.6
CCTV_DROP_WITHIN_SEC = 0.5


@dataclass
class RuleHit:
    rule_index: int
    rule_type: str
    label: str
    track_ids: tuple[int, ...]
    bbox: list[float]
    detail: str
    depths: tuple[float, ...]


# ---------------------------------------------------------------- geometry


def _h(b: list[float]) -> float:
    return max(1e-6, b[3] - b[1])


def _centre(b: list[float]) -> tuple[float, float]:
    return ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)


def _dist(p: tuple[float, float], q: tuple[float, float]) -> float:
    return math.hypot(p[0] - q[0], p[1] - q[1])


def _union(boxes: list[list[float]]) -> list[float]:
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _window(history: list[tuple[float, list[float]]], t_end: float, length: float) -> list[tuple[float, list[float]]]:
    return [e for e in history if t_end - length - EPS <= e[0] <= t_end + EPS]


def _moved(track: dict) -> bool:
    """True when the box moved or changed height by PROXIMITY_MIN_MOTION within the last second."""
    hist = track.get("box_history") or []
    if len(hist) < 2:
        return False
    win = _window(hist, hist[-1][0], PROXIMITY_MOTION_WINDOW_SEC)
    h = median(_h(b) for _, b in win)
    if h <= 0:
        return False
    first = win[0][1]
    return any(_dist(_centre(first), _centre(b)) / h >= PROXIMITY_MIN_MOTION
               or abs(_h(b) - _h(first)) / h >= PROXIMITY_MIN_MOTION for _, b in win[1:])


def normalized_speed(track: dict, window_sec: float = 0.5) -> float | None:
    """Box-centre speed in box heights per second over the last `window_sec` of `box_history`.

    None when the window spans less than 0.4 s, or the box height changed by more than 30 %.
    """
    hist = track.get("box_history") or []
    if len(hist) < 2:
        return None
    win = _window(hist, hist[-1][0], window_sec)
    span = win[-1][0] - win[0][0]
    if span < 0.4 - EPS:
        return None
    heights = [_h(b) for _, b in win]
    if max(heights) / min(heights) - 1.0 > 0.3:
        return None
    disp = _dist(_centre(win[0][1]), _centre(win[-1][1]))
    return disp / median(heights) / span


def _median_centre(entries: list[tuple[float, list[float]]]) -> tuple[float, float]:
    return (median(_centre(b)[0] for _, b in entries), median(_centre(b)[1] for _, b in entries))


# ---------------------------------------------------------------- engine


class RuleEngine:
    def __init__(self, plan: DetectionPlan, zones: dict[str, list[tuple[float, float]]], fps: float,
                 frame_size: tuple[int, int], camera_mode: str, max_depth_m: float = 60.0) -> None:
        self.plan = plan
        self.zones = {k: [tuple(p) for p in v] for k, v in zones.items()}
        self.fps = float(fps) if fps and fps > 0 else 30.0
        self.width, self.height = frame_size
        self.camera_mode = camera_mode
        self.max_depth_m = float(max_depth_m)
        self.rules: list[FastRule] = list(plan.fast_rules)
        classes = list(plan.yolo_classes)

        self._collision: dict[int, CarCollisionDetector] = {}
        for i, r in enumerate(self.rules):
            if r.zone is not None and r.zone not in self.zones:
                raise ValueError(f"rule {i} ({r.type}) names unknown zone '{r.zone}'")
            for name in (r.subject, r.other):
                if name is not None and name not in classes:
                    raise ValueError(f"rule {i} ({r.type}) uses class '{name}' that the plan does not detect")
            if r.type == "collision_ttc":
                vehicles = {classes.index(n) for n in VEHICLE_NAMES if n in classes}
                if not vehicles:
                    raise ValueError("collision_ttc needs at least one vehicle class in the plan")
                self._vehicle_names = {n for n in VEHICLE_NAMES if n in classes}
                if camera_mode == "dashcam":
                    self._collision[i] = CarCollisionDetector(fps=self.fps, vehicle_classes=vehicles)

        self._durations: dict[tuple[int, tuple[int, ...]], list[float]] = {}  # key -> [first_t, last_t]
        self._attr: dict[tuple[int, int], deque] = {}  # (rule, track) -> (t, item seen on head)
        self._last_seen: dict[int, float] = {}  # track id -> last time it was measured
        self._cctv: dict[tuple[int, tuple[int, int]], dict[str, Any]] = {}
        self._step = -1

    # ------------------------------------------------------------ helpers

    def _label(self, r: FastRule) -> str:
        return r.label or (self.plan.event_labels[0] if self.plan.event_labels else r.type)

    def _threshold(self, r: FastRule) -> float:
        return r.threshold if r.threshold is not None else DEFAULT_THRESHOLD.get(r.type, 0.0)

    def _min_duration(self, r: FastRule) -> float:
        return r.min_duration_sec if r.min_duration_sec is not None else DEFAULT_MIN_DURATION[r.type]

    def _qualify(self, idx: int, ids: tuple[int, ...], t: float, start: float | None = None) -> float:
        """Record that (rule, tracks) qualifies at `t`; return how long it has qualified."""
        key = (idx, ids)
        span = self._durations.get(key)
        if span is None or t - span[1] > GAP_TOLERANCE_SEC + EPS:
            span = [t if start is None else start, t]
            self._durations[key] = span
        span[1] = t
        return t - span[0]

    def _foot(self, b: list[float]) -> tuple[float, float]:
        return ((b[0] + b[2]) * 0.5 / self.width, b[3] / self.height)

    def _in_zone(self, b: list[float], zone: str | None) -> bool:
        if zone is None:
            return True
        fx, fy = self._foot(b)
        return AnomalyDetector._point_in_polygon(fx, fy, self.zones[zone])

    def _present(self, tracks: list[dict], cls: str) -> list[dict]:
        """Tracks of `cls` measured now or lost for at most LOST_PRESENT_SEC."""
        return [t for t in tracks if t["class_name"] == cls
                and t.get("time_since_update", 0) / self.fps <= LOST_PRESENT_SEC + EPS]

    def _hit(self, idx: int, r: FastRule, tracks: list[dict], detail: str, bbox: list[float] | None = None
             ) -> RuleHit:
        ids = tuple(sorted(int(t["id"]) for t in tracks))
        by_id = {int(t["id"]): t for t in tracks}
        return RuleHit(idx, r.type, self._label(r), ids,
                       list(bbox) if bbox is not None else _union([t["bbox"] for t in tracks]), detail,
                       tuple(float(by_id[i].get("depth", 0.0)) for i in ids))

    # ------------------------------------------------------------ evaluate

    def evaluate(self, tracks: list[dict], t_sec: float, frame_idx: int) -> list[RuleHit]:
        self._step += 1  # processed-frame counter: frame-count windows are meant at the processed rate
        live = [t for t in tracks if t.get("time_since_update", 0) == 0]
        for t in live:
            self._last_seen[int(t["id"])] = t_sec
        hits: list[RuleHit] = []
        for idx, r in enumerate(self.rules):
            handler = getattr(self, f"_rule_{r.type}")
            hits.extend(handler(idx, r, tracks, live, t_sec, frame_idx))
        self._prune(t_sec)
        return hits

    def _prune(self, t: float) -> None:
        for key in [k for k, s in self._durations.items() if t - s[1] > STATE_PRUNE_SEC + EPS]:
            del self._durations[key]
        gone = {tid for tid, last in self._last_seen.items() if t - last > STATE_PRUNE_SEC + EPS}
        for tid in gone:
            del self._last_seen[tid]
        for key in [k for k in self._attr if k[1] in gone]:
            del self._attr[key]
        for key in [k for k in self._cctv if set(k[1]) & gone]:
            del self._cctv[key]

    def _per_track(self, idx: int, r: FastRule, candidates: list[dict], t: float, detail: str) -> list[RuleHit]:
        out = []
        for tr in candidates:
            if self._qualify(idx, (int(tr["id"]),), t) >= self._min_duration(r) - EPS:
                out.append(self._hit(idx, r, [tr], detail))
        return out

    # ------------------------------------------------------------ rules

    def _rule_object_presence(self, idx, r, tracks, live, t, frame_idx):
        cands = [tr for tr in live if tr["class_name"] == r.subject and tr.get("status", 1) == 1]
        return self._per_track(idx, r, cands, t, f"{r.subject} present")

    def _rule_object_absence(self, idx, r, tracks, live, t, frame_idx):
        if self._present(tracks, r.subject):
            return []
        if self._qualify(idx, (), t) < self._min_duration(r) - EPS:
            return []
        return [RuleHit(idx, r.type, self._label(r), (), [0.0, 0.0, float(self.width), float(self.height)],
                        f"no {r.subject} in view", ())]

    def _rule_zone_entry(self, idx, r, tracks, live, t, frame_idx):
        cands = [tr for tr in live if tr["class_name"] == r.subject and self._in_zone(tr["bbox"], r.zone)]
        return self._per_track(idx, r, cands, t, f"{r.subject} entered zone {r.zone}")

    def _rule_dwell_time(self, idx, r, tracks, live, t, frame_idx):
        cands = [tr for tr in live if tr["class_name"] == r.subject and self._in_zone(tr["bbox"], r.zone)]
        where = f"zone {r.zone}" if r.zone else "view"
        return self._per_track(idx, r, cands, t, f"{r.subject} dwelling in {where}")

    def _rule_rapid_velocity_spike(self, idx, r, tracks, live, t, frame_idx):
        thr = self._threshold(r)
        cands = []
        for tr in live:
            if tr["class_name"] != r.subject:
                continue
            v = normalized_speed(tr)
            if v is not None and v > thr:
                cands.append(tr)
        return self._per_track(idx, r, cands, t, f"{r.subject} moving faster than {thr:g} box heights/s")

    def _rule_missing_attribute(self, idx, r, tracks, live, t, frame_idx):
        top = HEAD_TOP_FRACTION.get(self.camera_mode, HEAD_TOP_FRACTION["dashcam"])
        items = self._present(tracks, r.other)
        out = []
        for tr in live:
            if tr["class_name"] != r.subject:
                continue
            b = tr["bbox"]
            h = _h(b)
            if h < MISSING_ATTR_MIN_H:
                continue
            w = b[2] - b[0]
            hx1, hx2 = b[0] + HEAD_SIDE_MARGIN * w, b[2] - HEAD_SIDE_MARGIN * w
            hy1, hy2 = b[1], b[1] + top * h
            on_head = any(hx1 <= _centre(it["bbox"])[0] <= hx2 and hy1 <= _centre(it["bbox"])[1] <= hy2
                          for it in items)
            seq = self._attr.setdefault((idx, int(tr["id"])), deque())
            seq.append((t, on_head))
            while seq and seq[0][0] < t - MISSING_ATTR_WINDOW_SEC - EPS:
                seq.popleft()
            if len(seq) < MISSING_ATTR_MIN_FRAMES or t - seq[0][0] < MISSING_ATTR_WINDOW_SEC - EPS:
                continue
            seen = sum(1 for _, s in seq if s) / len(seq)
            if seen >= self._threshold(r):
                continue
            # The full evidence window counts toward the minimum duration.
            if self._qualify(idx, (int(tr["id"]),), t, start=seq[0][0]) >= self._min_duration(r) - EPS:
                out.append(self._hit(idx, r, [tr], f"{r.other} seen on head in {seen:.0%} of frames"))
        return out

    def _rule_proximity_interaction(self, idx, r, tracks, live, t, frame_idx):
        thr = self._threshold(r)
        old = [tr for tr in live if tr.get("age", 0) / self.fps >= PROXIMITY_MIN_AGE_SEC - EPS]
        subs = [tr for tr in old if tr["class_name"] == r.subject]
        others = subs if r.other in (None, r.subject) else [tr for tr in old if tr["class_name"] == r.other]
        pairs = []
        for a in subs:
            for b in others:
                if a["id"] == b["id"] or (others is subs and a["id"] > b["id"]):
                    continue
                d = _dist(_centre(a["bbox"]), _centre(b["bbox"])) / ((_h(a["bbox"]) + _h(b["bbox"])) * 0.5)
                if is_person(a["class_name"]) and is_person(b["class_name"]) and not (_moved(a) or _moved(b)):
                    continue  # people standing still together are not interacting
                if d < thr:
                    pairs.append((d, a, b))
        if not pairs:
            return []
        involved = {int(x["id"]): x for _, a, b in pairs for x in (a, b)}
        if len(involved) > PROXIMITY_CROWD:
            if self._qualify(idx, (), t) < self._min_duration(r) - EPS:
                return []
            return [RuleHit(idx, r.type, self._label(r), (), _union([x["bbox"] for x in involved.values()]),
                            f"{len(involved)} {r.subject} tracks in close proximity", ())]
        out = []
        for d, a, b in sorted(pairs, key=lambda p: p[0])[:PROXIMITY_MAX_PAIRS]:
            ids = tuple(sorted((int(a["id"]), int(b["id"]))))
            if self._qualify(idx, ids, t) >= self._min_duration(r) - EPS:
                out.append(self._hit(idx, r, [a, b], f"distance {d:.2f} box heights"))
        return out

    def _rule_abandoned_object(self, idx, r, tracks, live, t, frame_idx):
        owners = self._present(tracks, r.other) if r.other else []
        out = []
        for tr in live:
            if tr["class_name"] != r.subject:
                continue
            hist = tr.get("box_history") or []
            if not hist or hist[-1][0] - hist[0][0] < ABANDON_LOOKBACK_SEC - ABANDON_LOOKBACK_SLACK_SEC - EPS:
                continue
            now = _median_centre(_window(hist, hist[-1][0], MEDIAN_WINDOW_SEC))
            then = _median_centre(_window(hist, hist[0][0] + MEDIAN_WINDOW_SEC, MEDIAN_WINDOW_SEC))
            h = median(_h(b) for _, b in hist)
            if _dist(now, then) >= ABANDON_STILL_FRACTION * h:
                continue
            c = _centre(tr["bbox"])
            if any(_dist(c, _centre(o["bbox"])) < ABANDON_OWNER_RADIUS * _h(o["bbox"]) for o in owners):
                continue
            if self._qualify(idx, (int(tr["id"]),), t) >= self._min_duration(r) - EPS:
                out.append(self._hit(idx, r, [tr], f"{r.subject} unattended"))
        return out

    def _rule_collision_ttc(self, idx, r, tracks, live, t, frame_idx):
        if self.camera_mode == "dashcam":
            det = self._collision[idx]
            step = self._step
            active = det.process_frame(tracks, step, t)
            det.completed_events.clear()  # events are reported through hits; keep memory flat
            # Contact frames only matter for active events and for the linger window; forget the rest.
            stale = [pair for pair, f in det._last_contact_frame.items()
                     if pair not in det.active_events and step - f > det.event_linger_frames]
            for pair in stale:
                del det._last_contact_frame[pair]
            by_id = {int(tr["id"]): tr for tr in tracks}
            out = []
            for ev in active:
                if ev.end_frame != step:  # lingering after contact ended: not a hit
                    continue
                pair = [by_id[i] for i in (ev.car_a_id, ev.car_b_id) if i in by_id]
                if len(pair) != 2:
                    continue
                # A depth at the range limit is not a measurement, so "equal depth" means nothing there.
                if any(float(tr.get("depth", 0.0)) >= SATURATED_DEPTH_SHARE * self.max_depth_m for tr in pair):
                    continue
                out.append(self._hit(idx, r, pair, f"impact {ev.impact_speed_kmh:.1f} km/h",
                                     bbox=ev.bbox_contact))
            return out
        return self._collision_2d(idx, r, live, t)

    def _collision_2d(self, idx, r, live, t):
        vehicles = [tr for tr in live if tr["class_name"] in self._vehicle_names]
        out = []
        for i, a in enumerate(vehicles):
            for b in vehicles[i + 1:]:
                ids = tuple(sorted((int(a["id"]), int(b["id"]))))
                key = (idx, ids)
                iou = compute_box_iou(a["bbox"], b["bbox"])
                st = self._cctv.get(key)
                if st is not None and st["confirmed"]:
                    if iou >= CCTV_SUSTAIN_IOU:
                        st["last"] = t
                        out.append(self._hit(idx, r, [a, b], f"2-D contact, IoU {iou:.2f}"))
                    else:
                        del self._cctv[key]
                    continue
                if st is not None:  # contact seen, waiting for the speed drop
                    if t - st["contact_t"] > CCTV_DROP_WITHIN_SEC + EPS:
                        del self._cctv[key]
                        st = None
                    else:
                        for tr, v0 in ((a, st["va"]), (b, st["vb"])):
                            v = normalized_speed(tr)
                            if v0 and v is not None and v <= (1.0 - CCTV_DROP_FRACTION) * v0:
                                st["confirmed"] = True
                                break
                        if st["confirmed"] and iou >= CCTV_SUSTAIN_IOU:
                            out.append(self._hit(idx, r, [a, b], f"2-D impact, IoU {iou:.2f}"))
                        continue
                if iou < CCTV_CONTACT_IOU:
                    continue
                closing = self._closing_speed(a, b)
                if closing is None or closing < CCTV_CLOSING_BH_PER_SEC:
                    continue
                self._cctv[key] = {"contact_t": t, "va": normalized_speed(a), "vb": normalized_speed(b),
                                   "confirmed": False, "last": t}
        return out

    @staticmethod
    def _closing_speed(a: dict, b: dict) -> float | None:
        """Rate at which the box centres approach, in mean box heights per second, over the last 0.5 s."""
        ha, hb = a.get("box_history") or [], b.get("box_history") or []
        if len(ha) < 2 or len(hb) < 2:
            return None
        t_now = min(ha[-1][0], hb[-1][0])
        pa, pb = _window(ha, t_now, MEDIAN_WINDOW_SEC), _window(hb, t_now, MEDIAN_WINDOW_SEC)
        if not pa or not pb:
            return None
        t0 = max(pa[0][0], pb[0][0])
        a0 = next(bx for tt, bx in pa if tt >= t0 - EPS)
        b0 = next(bx for tt, bx in pb if tt >= t0 - EPS)
        dt = t_now - t0
        if dt < 0.2:
            return None
        mean_h = (_h(a["bbox"]) + _h(b["bbox"])) * 0.5
        d_then = _dist(_centre(a0), _centre(b0))
        d_now = _dist(_centre(pa[-1][1]), _centre(pb[-1][1]))
        return (d_then - d_now) / mean_h / dt
