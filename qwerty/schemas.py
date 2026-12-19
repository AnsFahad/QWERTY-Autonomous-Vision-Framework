"""Pydantic models for VLM input/output and persisted incident records."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

RuleType = Literal[
    "collision_ttc",
    "object_presence",
    "object_absence",
    "missing_attribute",
    "proximity_interaction",
    "dwell_time",
    "rapid_velocity_spike",
    "zone_entry",
    "abandoned_object",
]
Severity = Literal["low", "medium", "high", "critical"]
Mode = Literal["fast_rule", "visual_match", "semantic_action"]
VerificationStatus = Literal["vlm_verified", "unverified_deterministic_fallback"]


def _norm(value: Any) -> Any:
    return value.strip().lower() if isinstance(value, str) else value


def _norm_list(value: Any, dedupe: bool) -> Any:
    """Strip and lower-case each string; drop empty entries; optionally keep first occurrences only."""
    if not isinstance(value, list):
        return value
    out: list[Any] = []
    for item in value:
        item = _norm(item)
        if item == "" or (dedupe and item in out):
            continue
        out.append(item)
    return out


class FastRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: RuleType
    subject: str
    other: str | None = None
    zone: str | None = None
    min_duration_sec: float | None = None
    threshold: float | None = None
    label: str | None = None

    @field_validator("subject", "other", "label", mode="before")
    @classmethod
    def _lower(cls, v: Any) -> Any:
        return _norm(v)


class CompiledPlan(BaseModel):
    """What the compiler model returns. Fields owned by code (prompt, source) are absent on purpose."""

    model_config = ConfigDict(extra="forbid")

    yolo_classes: list[str] = Field(min_length=1, max_length=20)
    fast_rules: list[FastRule]
    needs_semantic_scan: bool
    vlm_rubric: str
    event_labels: list[str] = Field(min_length=1, max_length=5)


class DetectionPlan(BaseModel):
    """The run's detection plan, built by code from a CompiledPlan or the keyword fallback."""

    model_config = ConfigDict(extra="forbid")

    prompt: str
    yolo_classes: list[str] = Field(min_length=1, max_length=20)
    fast_rules: list[FastRule]
    needs_semantic_scan: bool
    vlm_rubric: str
    event_labels: list[str]
    source: Literal["llm", "keyword_fallback"]
    source_reason: str = ""

    @field_validator("yolo_classes", mode="before")
    @classmethod
    def _classes(cls, v: Any) -> Any:
        return _norm_list(v, dedupe=True)

    @field_validator("event_labels", mode="before")
    @classmethod
    def _labels(cls, v: Any) -> Any:
        return _norm_list(v, dedupe=False)

    @classmethod
    def from_compiled(cls, c: CompiledPlan, prompt: str) -> DetectionPlan:
        return cls(
            prompt=prompt,
            yolo_classes=list(c.yolo_classes),
            fast_rules=[r.model_copy() for r in c.fast_rules],
            needs_semantic_scan=c.needs_semantic_scan,
            vlm_rubric=c.vlm_rubric,
            event_labels=list(c.event_labels),
            source="llm",
        )


class ModelVerdict(BaseModel):
    """Verifier output. Times are tile indices (1-4) of the montage, mapped to timestamps by code."""

    model_config = ConfigDict(extra="forbid")

    is_anomaly: bool
    anomaly_type: str
    severity: Severity
    confidence: float = Field(ge=0, le=1)
    reasoning: str
    evidence_tile: int = Field(ge=1, le=4)
    first_tile: int = Field(ge=1, le=4)
    last_tile: int = Field(ge=1, le=4)


class MatchVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    is_match: bool
    confidence: float = Field(ge=0, le=1)
    reasoning: str


class ReferenceClasses(BaseModel):
    model_config = ConfigDict(extra="forbid")

    classes: list[str] = Field(min_length=1, max_length=3)

    @field_validator("classes", mode="before")
    @classmethod
    def _classes(cls, v: Any) -> Any:
        return _norm_list(v, dedupe=True)


class IncidentVerdict(BaseModel):
    is_anomaly: bool
    mode: Mode
    anomaly_type: str
    severity: Severity
    confidence: float = Field(ge=0, le=1)
    reasoning: str
    evidence_timestamp: str
    verification_status: VerificationStatus


class Incident(BaseModel):
    incident_id: int
    verdict: IncidentVerdict
    track_ids: list[int]
    start_sec: float
    peak_sec: float
    end_sec: float
    start_timestamp: str
    peak_timestamp: str
    end_timestamp: str
    similarity: float | None = None
    snapshot_paths: list[str] = Field(default_factory=list)
    montage_path: str | None = None
    detail: str = ""
    wall_clock: str | None = None
    also_detected_by: list[str] = Field(default_factory=list)
