"""
Car-to-Car Collision Detection and Timestamp Event Management Module.
Monitors inter-vehicle 3D Euclidean distances, bounding box overlap, and kinematic impact impulses
to identify and cluster car collision events with millisecond-accurate timestamps.
"""
from dataclasses import dataclass, field
from typing import List, Dict, Any, Tuple, Optional, Set
import numpy as np

def format_timestamp(seconds: float) -> str:
    """Format seconds into HH:MM:SS.mmm or MM:SS.mmm string."""
    if seconds < 0:
        seconds = 0.0
    total_ms = int(round(seconds * 1000))
    ms = total_ms % 1000
    total_sec = total_ms // 1000
    sec = total_sec % 60
    total_min = total_sec // 60
    minutes = total_min % 60
    hours = total_min // 60

    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{sec:02d}.{ms:03d}"
    return f"{minutes:02d}:{sec:02d}.{ms:03d}"

@dataclass
class CollisionEvent:
    """Represents a continuous collision episode between two vehicles."""
    event_id: int
    car_a_id: int
    car_b_id: int
    start_frame: int
    end_frame: int
    peak_impact_frame: int
    start_time_sec: float
    end_time_sec: float
    impact_time_sec: float
    start_timestamp: str
    end_timestamp: str
    impact_timestamp: str
    impact_speed_kmh: float
    severity: float  # 0.0 to 1.0
    location_3d: Tuple[float, float, float]
    bbox_contact: List[float]
    confidence: float = 0.90
    resolved: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "car_a_id": self.car_a_id,
            "car_b_id": self.car_b_id,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "impact_frame": self.peak_impact_frame,
            "start_time_sec": round(self.start_time_sec, 3),
            "end_time_sec": round(self.end_time_sec, 3),
            "impact_time_sec": round(self.impact_time_sec, 3),
            "start_timestamp": self.start_timestamp,
            "end_timestamp": self.end_timestamp,
            "impact_timestamp": self.impact_timestamp,
            "duration_sec": round(self.end_time_sec - self.start_time_sec, 3),
            "impact_speed_kmh": round(self.impact_speed_kmh, 1),
            "severity": round(self.severity, 2),
            "location_3d": [round(c, 2) for c in self.location_3d],
            "bbox_contact": [round(b, 1) for b in self.bbox_contact],
        }

class CarCollisionDetector:
    """
    Automated pairwise car-to-car collision detector.
    Analyzes tracked vehicle trajectories and generates aggregated collision timestamp events.
    """

    def __init__(
        self,
        fps: float = 30.0,
        contact_iou_threshold: float = 0.18,
        max_depth_delta: float = 2.0,
        max_3d_contact_dist: float = 2.0,
        min_impact_speed_kmh: float = 8.0,
        event_linger_frames: int = 15,
        min_event_frames: int = 2,
        vehicle_classes: Optional[Set[int]] = None,
    ):
        self.fps = fps
        self.contact_iou_thresh = contact_iou_threshold
        self.max_depth_delta = max_depth_delta
        self.max_3d_contact_dist = max_3d_contact_dist
        self.min_impact_speed_kmh = min_impact_speed_kmh
        self.event_linger_frames = event_linger_frames
        self.min_event_frames = min_event_frames
        # Classes considered vehicles: 2: car, 3: motorcycle, 5: bus, 7: truck
        self.vehicle_classes = vehicle_classes or {1, 2, 3, 5, 7}

        self.next_event_id = 1
        self.active_events: Dict[Tuple[int, int], CollisionEvent] = {}
        self.completed_events: List[CollisionEvent] = []
        self._last_contact_frame: Dict[Tuple[int, int], int] = {}

    def reset(self):
        self.next_event_id = 1
        self.active_events.clear()
        self.completed_events.clear()
        self._last_contact_frame.clear()

    @staticmethod
    def _compute_iou(boxA: List[float], boxB: List[float]) -> float:
        x1 = max(boxA[0], boxB[0])
        y1 = max(boxA[1], boxB[1])
        x2 = min(boxA[2], boxB[2])
        y2 = min(boxA[3], boxB[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        areaA = max(0.0, boxA[2] - boxA[0]) * max(0.0, boxA[3] - boxA[1])
        areaB = max(0.0, boxB[2] - boxB[0]) * max(0.0, boxB[3] - boxB[1])
        union = areaA + areaB - inter
        return inter / union if union > 1e-6 else 0.0

    def process_frame(
        self, tracks: List[Dict[str, Any]], frame_id: int, current_time_sec: Optional[float] = None
    ) -> List[CollisionEvent]:
        """
        Evaluate frame tracks for car-to-car collision contacts.
        Returns list of active collision events currently occurring at this frame.
        """
        if current_time_sec is None:
            current_time_sec = frame_id / max(1.0, self.fps)

        # Filter confirmed vehicle tracks actively updated in this frame (exclude coasting ghosts)
        vehicle_tracks = [
            t for t in tracks
            if t.get("class_id", 2) in self.vehicle_classes
            and t.get("status", 1) == 1
            and t.get("time_since_update", 0) == 0
            and t.get("hits", 3) >= 2
        ]

        active_contact_pairs: Set[Tuple[int, int]] = set()

        # Pairwise examination
        n = len(vehicle_tracks)
        for i in range(n):
            tA = vehicle_tracks[i]
            for j in range(i + 1, n):
                tB = vehicle_tracks[j]

                pair_key = (min(tA["id"], tB["id"]), max(tA["id"], tB["id"]))

                # 1. Check 2D bounding overlap and 3D depth delta
                iou_2d = self._compute_iou(tA["bbox"], tB["bbox"])
                posA = tA.get("pos_3d", (0.0, 0.0, 10.0))
                posB = tB.get("pos_3d", (0.0, 0.0, 10.0))
                depth_delta = abs(posA[2] - posB[2])

                # 2. Check 3D Euclidean distance
                dx = posA[0] - posB[0]
                dy = posA[1] - posB[1]
                dz = posA[2] - posB[2]
                dist_3d = np.sqrt(dx * dx + dy * dy + dz * dz)

                # 3. Suppress duplicate/nested detections of the same physical vehicle
                # (e.g. YOLO classifying the same vehicle as both 'car' and 'truck')
                boxA, boxB = tA["bbox"], tB["bbox"]
                center_dist_2d = np.hypot(
                    ((boxA[0] + boxA[2]) - (boxB[0] + boxB[2])) * 0.5,
                    ((boxA[1] + boxA[3]) - (boxB[1] + boxB[3])) * 0.5,
                )
                if (iou_2d > 0.65 and center_dist_2d < 30.0) or (iou_2d > 0.85 and dist_3d < 1.0):
                    continue

                velA = tA.get("velocity_3d", (0.0, 0.0, 0.0))
                velB = tB.get("velocity_3d", (0.0, 0.0, 0.0))
                rv = np.array(velA) - np.array(velB)
                rel_speed_kmh = float(np.linalg.norm(rv) * 3.6)

                accA = float(np.linalg.norm(tA.get("acceleration_3d", (0.0, 0.0, 0.0))))
                accB = float(np.linalg.norm(tB.get("acceleration_3d", (0.0, 0.0, 0.0))))

                # True physical crash signature:
                # - Physical contact requires actual 2D bounding envelope overlap AND matching 3D depth
                # - Plus impact dynamics: severe deceleration impulse (acc >= 4.5 m/s^2),
                #   OR high relative impact closing speed (rel_speed >= 15 km/h with overlap),
                #   OR heavy structural interpenetration (iou_2d >= 0.40)
                is_in_active_event = pair_key in self.active_events

                if is_in_active_event:
                    # Linger/sustain ongoing collision until vehicles separate
                    in_contact = (iou_2d >= 0.10 and depth_delta <= 2.2)
                else:
                    contact_geometry = (iou_2d >= self.contact_iou_thresh and depth_delta <= self.max_depth_delta)
                    has_impact_kinetics = (
                        (rel_speed_kmh >= 15.0 and iou_2d >= 0.22) or
                        (accA >= 4.5 or accB >= 4.5) or
                        (iou_2d >= 0.40 and depth_delta <= 1.2)
                    )
                    in_contact = contact_geometry and has_impact_kinetics

                if in_contact:
                    active_contact_pairs.add(pair_key)
                    self._last_contact_frame[pair_key] = frame_id

                    # Union bounding box for collision zone
                    bA, bB = tA["bbox"], tB["bbox"]
                    contact_bbox = [
                        min(bA[0], bB[0]), min(bA[1], bB[1]),
                        max(bA[2], bB[2]), max(bA[3], bB[3])
                    ]
                    loc_3d = (
                        (posA[0] + posB[0]) * 0.5,
                        (posA[1] + posB[1]) * 0.5,
                        (posA[2] + posB[2]) * 0.5,
                    )
                    severity = float(np.clip(0.5 + (rel_speed_kmh / 40.0) + (iou_2d * 0.5), 0.5, 1.0))

                    if pair_key not in self.active_events:
                        # Start new collision event
                        event = CollisionEvent(
                            event_id=self.next_event_id,
                            car_a_id=pair_key[0],
                            car_b_id=pair_key[1],
                            start_frame=frame_id,
                            end_frame=frame_id,
                            peak_impact_frame=frame_id,
                            start_time_sec=current_time_sec,
                            end_time_sec=current_time_sec,
                            impact_time_sec=current_time_sec,
                            start_timestamp=format_timestamp(current_time_sec),
                            end_timestamp=format_timestamp(current_time_sec),
                            impact_timestamp=format_timestamp(current_time_sec),
                            impact_speed_kmh=rel_speed_kmh,
                            severity=severity,
                            location_3d=loc_3d,
                            bbox_contact=contact_bbox,
                        )
                        self.next_event_id += 1
                        self.active_events[pair_key] = event
                    else:
                        # Update existing event episode
                        event = self.active_events[pair_key]
                        event.end_frame = frame_id
                        event.end_time_sec = current_time_sec
                        event.end_timestamp = format_timestamp(current_time_sec)
                        event.bbox_contact = contact_bbox
                        event.location_3d = loc_3d

                        # Track peak impact instant
                        if rel_speed_kmh > event.impact_speed_kmh or severity > event.severity:
                            event.peak_impact_frame = frame_id
                            event.impact_time_sec = current_time_sec
                            event.impact_timestamp = format_timestamp(current_time_sec)
                            event.impact_speed_kmh = max(event.impact_speed_kmh, rel_speed_kmh)
                            event.severity = max(event.severity, severity)

        # Check for expired/resolved events (no contact for > linger_frames)
        for pair_key in list(self.active_events.keys()):
            last_f = self._last_contact_frame.get(pair_key, 0)
            if frame_id - last_f > self.event_linger_frames:
                event = self.active_events.pop(pair_key)
                event.resolved = True
                if (event.end_frame - event.start_frame + 1) >= self.min_event_frames:
                    self.completed_events.append(event)

        return list(self.active_events.values())

    def finalize(self, total_frames: int) -> List[CollisionEvent]:
        """Finalize all remaining active collision events at end of video."""
        for pair_key, event in self.active_events.items():
            event.resolved = True
            if (event.end_frame - event.start_frame + 1) >= self.min_event_frames:
                self.completed_events.append(event)
        self.active_events.clear()
        # Sort chronologically by impact timestamp
        self.completed_events.sort(key=lambda e: e.start_time_sec)
        return self.completed_events
