"""Compile a free-text search prompt into a DetectionPlan.

One structured VLM call when available; otherwise a deterministic keyword plan. Either way the
result is validated against the zones the user supplied.
"""

from __future__ import annotations

import logging
import re
from typing import Sequence

from qwerty.config import VLMConfig
from qwerty.rules import CORE_VEHICLE_NAMES
from qwerty.schemas import CompiledPlan, DetectionPlan, FastRule

log = logging.getLogger(__name__)

ZONE_SYNTAX = "--zone NAME=x,y;x,y;x,y"
MAX_CLASSES = 20

COMPILER_SYSTEM = f"""You configure a video analysis system used for public-safety monitoring of \
CCTV and dashcam footage. Turn the user's search request into a detection plan.

Fields:
- yolo_classes: 1-20 short, lower-case object nouns an open-vocabulary detector should find \
(for example "person", "car", "helmet", "backpack", "knife"). Include every subject and other you use in a rule.
- fast_rules: deterministic rules evaluated on every frame. Use only these types:
  - collision_ttc: two vehicles collide (subject: a vehicle class). Defaults: min_duration_sec 0.
  - object_presence: a subject object is visible. Defaults: min_duration_sec 0.5.
  - object_absence: no subject object anywhere in view. Defaults: min_duration_sec 5.0.
  - missing_attribute: a subject lacks a worn item `other` (e.g. person without helmet). \
Defaults: threshold 0.2 (fraction of frames the item is seen on the head), min_duration_sec 1.0.
  - proximity_interaction: subject and other (or two subjects) come very close. \
Defaults: threshold 0.6 (centre distance / mean box height), min_duration_sec 1.0.
  - dwell_time: a subject stays inside a zone (anywhere if no zone). Defaults: min_duration_sec 10.0.
  - rapid_velocity_spike: a subject suddenly moves fast. Defaults: threshold 2.5 box heights per second.
  - zone_entry: a subject's feet enter a named zone. Defaults: min_duration_sec 0.
  - abandoned_object: a subject object stays still with no `other` (owner) nearby. \
Defaults: min_duration_sec 15.0.
  Leave threshold and min_duration_sec null to use the defaults. Give each rule a short label.
- needs_semantic_scan: true when the request is about behaviour, intent, violence, theft, falls, \
posture or anything boxes alone cannot show; false when the rules fully capture it.
- vlm_rubric: one or two sentences telling a reviewer what counts as a match when looking at frames.
- event_labels: 1-5 short nouns for what the user wants found (for example "fight", "collision").

Rules:
- `zone` must be one of the zone names listed in the request; never invent a zone.
- Prefer few precise rules over many loose ones.
"""


class MissingZoneError(ValueError):
    """The prompt needs a zone polygon that was not supplied."""

    def __init__(self, zone: str) -> None:
        self.zone = zone
        super().__init__(
            f"The prompt needs a zone ('{zone}') but none was given. "
            f"Add one with {ZONE_SYNTAX} (normalised 0-1 coordinates, at least 3 points)."
        )


# ---------------------------------------------------------------- keyword fallback

VEHICLES = ["car", "truck", "bus", "motorcycle"]
BAG_CLASSES = ["backpack", "handbag", "suitcase"]
COLLISION_WORDS = ["collision", "crash", "accident", "collide"]
HELMET_WORDS = ["helmet", "hard hat"]
ZONE_WORDS = ["restricted", "trespass", "no-go", "no go", "zone"]
PERSON_WORDS = ["person", "people", "someone", "pedestrian", "intruder", "man", "woman", "worker", "human"]
COUNT_PHRASES = [r"how many", r"count(?:ing)?\b", r"number of", r"total (?:of|number)"]
ABANDON_WORDS = ["abandon", "unattended", "left behind"]
BAG_WORDS = ["bag", "backpack", "suitcase", "luggage"]
# Behaviour keyword -> event label noun.
BEHAVIOUR_WORDS = {
    "fight": "fight", "punch": "fight", "hit": "fight",
    "attack": "attack", "assault": "attack", "kill": "attack", "stab": "attack",
    "shoplift": "theft", "steal": "theft", "theft": "theft",
    "collapse": "fall", "fall": "fall", "faint": "fall",
}
ARMED_WORDS = {"attack", "kill", "stab"}

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]

_WORD_RE = re.compile(r"[^\W_]+(?:-[^\W_]+)*")


class _Text:
    """Lower-cased prompt with keyword tests: a keyword matches a word it starts (prefix match)."""

    def __init__(self, prompt: str) -> None:
        self.words = _WORD_RE.findall(prompt.lower())
        self.joined = " ".join(self.words)

    def has(self, keyword: str) -> bool:
        if " " in keyword:
            return re.search(r"(?<!\S)" + re.escape(keyword), self.joined) is not None
        return any(w.startswith(keyword) for w in self.words)

    def first(self, keywords: Sequence[str]) -> str | None:
        """The single-word keyword matched earliest in the prompt."""
        for w in self.words:
            for kw in keywords:
                if w.startswith(kw):
                    return kw
        return None

    def names(self, name: str) -> bool:
        """Whole-word match for a class name, allowing a plural ending."""
        return re.search(r"(?<!\S)" + re.escape(name) + r"(?:s|es)?(?!\S)", self.joined) is not None


def asks_for_count(prompt: str) -> bool:
    """True when the prompt asks for a number ("how many cars"); a search lists moments and does not count."""
    text = " ".join(_WORD_RE.findall(prompt.lower()))
    return any(re.search(r"(?<!\S)" + phrase, text) for phrase in COUNT_PHRASES)


def _zone_subjects(text: _Text) -> list[str]:
    """Who a zone prompt is about: the vehicles it names ("vehicle" means all of them), people when it names
    them, and people when it names neither."""
    vehicles = list(VEHICLES) if text.has("vehicle") else [v for v in VEHICLES if text.names(v)]
    people = any(text.names(w) for w in PERSON_WORDS) or text.has("trespass") or text.has("intruder")
    if vehicles and not people:
        return vehicles
    return (["person"] if people or not vehicles else []) + vehicles


class _PlanBuilder:
    def __init__(self) -> None:
        self.classes: list[str] = []
        self.rules: list[FastRule] = []
        self.labels: list[str] = []
        self.semantic = False

    def add_classes(self, names: Sequence[str]) -> None:
        for n in names:
            if n not in self.classes:
                self.classes.append(n)

    def add_label(self, label: str) -> None:
        if label not in self.labels:
            self.labels.append(label)


def keyword_plan(prompt: str, zones: Sequence[str] = ()) -> DetectionPlan:
    """Deterministic plan from keywords; used when no VLM is available."""
    text = _Text(prompt)
    zones = list(zones)
    b = _PlanBuilder()

    if any(text.has(k) for k in COLLISION_WORDS):
        b.add_classes(VEHICLES)
        b.rules.append(FastRule(type="collision_ttc", subject="car", label="collision"))
        b.add_label("collision")

    if any(text.has(k) for k in HELMET_WORDS):
        b.add_classes(["person", "helmet"])
        b.rules.append(FastRule(type="missing_attribute", subject="person", other="helmet", label="missing helmet"))
        b.add_label("missing helmet")
        b.semantic = True

    zone_kw = next((k for k in ZONE_WORDS if text.has(k)), None)
    if zone_kw is not None:
        if not zones:
            raise MissingZoneError(zone_kw)
        subjects = _zone_subjects(text)
        b.add_classes(subjects)
        for subject in subjects:
            for z in zones:
                b.rules.append(FastRule(type="zone_entry", subject=subject, zone=z, label="zone entry"))
        b.add_label("zone entry")

    if any(text.has(k) for k in ABANDON_WORDS) and any(text.has(k) for k in BAG_WORDS):
        b.add_classes(BAG_CLASSES + ["person"])
        for bag in BAG_CLASSES:
            b.rules.append(FastRule(type="abandoned_object", subject=bag, other="person", label="abandoned bag"))
        b.add_label("abandoned bag")
        b.semantic = True

    behaviour_kw = text.first(list(BEHAVIOUR_WORDS))
    if behaviour_kw is not None:
        label = BEHAVIOUR_WORDS[behaviour_kw]
        b.add_classes(["person"])
        if any(text.has(k) for k in ARMED_WORDS):
            b.add_classes(["knife"])
        b.rules.append(FastRule(type="proximity_interaction", subject="person", other="person", label=label))
        b.rules.append(FastRule(type="rapid_velocity_spike", subject="person", label=label))
        b.add_label(label)
        b.semantic = True

    for name in COCO_CLASSES:
        if name not in b.classes and text.names(name) and len(b.classes) < MAX_CLASSES:
            b.add_classes([name])
            b.rules.append(FastRule(type="object_presence", subject=name, label=name))
            b.add_label(name)

    if not b.classes:
        b.add_classes(["person", "car"])
        b.rules.append(FastRule(type="object_presence", subject="person", label="event"))
        b.add_label("event")
        b.semantic = True

    labels = ", ".join(b.labels)
    return DetectionPlan(
        prompt=prompt,
        yolo_classes=b.classes[:MAX_CLASSES],
        fast_rules=b.rules,
        needs_semantic_scan=b.semantic,
        vlm_rubric=f'Report only events that match the request "{prompt}" ({labels}).',
        event_labels=b.labels,
        source="keyword_fallback",
    )


# ---------------------------------------------------------------- compiler


def _request_text(prompt: str, zones: Sequence[str]) -> str:
    zone_line = ", ".join(zones) if zones else "none (do not use zone rules)"
    return f"Search request: {prompt}\nAvailable zone names: {zone_line}"


def _fallback(prompt: str, zones: Sequence[str], reason: str, online: bool = False) -> DetectionPlan:
    """`online`: the VLM is reachable though the prompt call failed, so scans can still back up a strict rule."""
    plan = keyword_plan(prompt, zones)
    update = {"source_reason": reason}
    if online and any(r.type == "collision_ttc" for r in plan.fast_rules):
        update["needs_semantic_scan"] = True  # as a compiled collision plan does
    return plan.model_copy(update=update)


def _post_validate(plan: DetectionPlan, zones: Sequence[str]) -> DetectionPlan:
    zones = list(zones)
    warnings: list[str] = []
    classes = list(plan.yolo_classes)
    rules: list[FastRule] = []
    default_label = plan.event_labels[0] if plan.event_labels else "event"

    has_collision = False
    for rule in plan.fast_rules:
        if rule.type == "collision_ttc":
            # One collision rule watches every vehicle class; a second would report each crash again.
            if has_collision:
                warnings.append("dropped duplicate collision_ttc rule")
                continue
            has_collision = True
        bound = [rule]
        if rule.zone is not None and rule.zone not in zones:
            if not zones and rule.type == "zone_entry":
                raise MissingZoneError(rule.zone)
            if not zones:
                # No zones were given, yet the model named one; this rule also works anywhere in view.
                warnings.append(f"ignored zone '{rule.zone}' on {rule.type} rule: no zones were given")
                bound = [rule.model_copy(update={"zone": None})]
            elif len(zones) == 1:
                bound = [rule.model_copy(update={"zone": zones[0]})]
            else:
                warnings.append(f"dropped {rule.type} rule: unknown zone '{rule.zone}'")
                continue
        elif rule.zone is None and rule.type == "zone_entry":
            if not zones:
                raise MissingZoneError(rule.label or "zone")
            bound = [rule.model_copy(update={"zone": z}) for z in zones]

        needed = [c for c in (rule.subject, rule.other) if c and c not in classes]
        if len(classes) + len(needed) > MAX_CLASSES:
            warnings.append(f"dropped {rule.type} rule: class limit reached")
            continue
        classes.extend(needed)

        for r in bound:
            rules.append(r if r.label else r.model_copy(update={"label": default_label}))

    # The collision rule only works on the detector's vehicle classes; a plan naming "vehicle" gets them.
    if any(r.type == "collision_ttc" for r in rules) and not set(classes) & set(CORE_VEHICLE_NAMES):
        room = max(0, MAX_CLASSES - len(classes))
        classes.extend(VEHICLES[:room])
        if room == 0:
            rules = [r for r in rules if r.type != "collision_ttc"]
            warnings.append("dropped collision_ttc rule: class limit reached")

    data = plan.model_dump()
    data.update(yolo_classes=classes, fast_rules=[r.model_dump() for r in rules],
                source_reason="; ".join(warnings))
    if any(r.type == "collision_ttc" for r in rules):
        # The collision rule is strict and misses many crashes; scans back it up, as in the online fallback.
        data["needs_semantic_scan"] = True
    return DetectionPlan(**data)


def compile_prompt(prompt: str, vlm, cfg: VLMConfig, zones: Sequence[str] = ()) -> DetectionPlan:
    """Prompt -> DetectionPlan. Raises MissingZoneError when the request needs a zone that was not given."""
    zones = list(zones)
    if cfg.local_only:
        return _fallback(prompt, zones, "local_only")
    if vlm is None or not getattr(vlm, "available", False):
        reason = (getattr(vlm, "last_error", None) if vlm is not None else None) or "unavailable"
        return _fallback(prompt, zones, reason)
    try:
        result = vlm.ask(COMPILER_SYSTEM, _request_text(prompt, zones), [], CompiledPlan, cfg.compiler_effort,
                         cfg.compiler_timeout_sec, lane="compile")
    except Exception as exc:  # noqa: BLE001 - any failure falls back
        log.warning("prompt compiler call failed: %s", type(exc).__name__)
        return _fallback(prompt, zones, f"error:{type(exc).__name__}", online=True)
    if result.value is None:
        return _fallback(prompt, zones, result.error or "invalid_output", online=True)
    return _post_validate(DetectionPlan.from_compiled(result.value, prompt), zones)
