"""v2 schemas and configuration presets."""

import pytest
from pydantic import ValidationError

from qwerty.config import SearchConfig, VLMConfig, apply_preset
from qwerty.schemas import (
    CompiledPlan,
    DetectionPlan,
    FastRule,
    Incident,
    IncidentVerdict,
    ModelVerdict,
    ReferenceClasses,
)


def _plan(**kw):
    base = dict(prompt="x", yolo_classes=["person"], fast_rules=[], needs_semantic_scan=False,
                vlm_rubric="r", event_labels=["crash"], source="llm")
    base.update(kw)
    return DetectionPlan(**base)


def test_plan_normalises_classes():
    p = _plan(yolo_classes=["Person", "person", " Car "], event_labels=["Crash"])
    assert p.yolo_classes == ["person", "car"] and p.event_labels == ["crash"]


def test_plan_rejects_empty_classes():
    with pytest.raises(ValidationError):
        _plan(yolo_classes=[])
    with pytest.raises(ValidationError):
        _plan(yolo_classes=["  "])


def test_plan_rejects_too_many_classes():
    with pytest.raises(ValidationError):
        _plan(yolo_classes=[f"c{i}" for i in range(21)])


def test_fast_rule_rejects_unknown_type_and_extra_fields():
    with pytest.raises(ValidationError):
        FastRule(type="teleport", subject="person")
    with pytest.raises(ValidationError):
        FastRule(type="zone_entry", subject="person", colour="red")


def test_fast_rule_normalises_case():
    r = FastRule(type="zone_entry", subject=" Person ", other=" Car ", label=" Intrusion ")
    assert (r.subject, r.other, r.label) == ("person", "car", "intrusion")


def test_compiled_plan_has_no_code_owned_fields():
    assert {"source", "prompt"}.isdisjoint(CompiledPlan.model_fields)


def test_compiled_plan_limits():
    ok = dict(yolo_classes=["person"], fast_rules=[], needs_semantic_scan=True, vlm_rubric="r",
              event_labels=["fight"])
    CompiledPlan(**ok)
    with pytest.raises(ValidationError):
        CompiledPlan(**{**ok, "event_labels": [f"e{i}" for i in range(6)]})
    with pytest.raises(ValidationError):
        CompiledPlan(**{**ok, "source": "llm"})


def test_from_compiled_sets_source_and_prompt():
    c = CompiledPlan(yolo_classes=["Car"], fast_rules=[FastRule(type="collision_ttc", subject="car")],
                     needs_semantic_scan=False, vlm_rubric="r", event_labels=["Collision"])
    p = DetectionPlan.from_compiled(c, "car crash")
    assert p.source == "llm" and p.prompt == "car crash"
    assert p.yolo_classes == ["car"] and p.event_labels == ["collision"]
    assert p.fast_rules[0].type == "collision_ttc" and p.source_reason == ""


def test_incident_verdict_matches_spec_fields():
    assert set(IncidentVerdict.model_fields) == {"is_anomaly", "mode", "anomaly_type", "severity", "confidence",
                                                 "reasoning", "evidence_timestamp", "verification_status"}


def test_incident_verdict_rejects_unknown_status():
    with pytest.raises(ValidationError):
        IncidentVerdict(is_anomaly=True, mode="fast_rule", anomaly_type="t", severity="low", confidence=0.5,
                        reasoning="", evidence_timestamp="00:01.000", verification_status="maybe")


def test_model_verdict_uses_tiles():
    with pytest.raises(ValidationError):
        ModelVerdict(is_anomaly=True, anomaly_type="t", severity="low", confidence=0.5, reasoning="",
                     evidence_tile=5, first_tile=1, last_tile=2)
    assert "evidence_timestamp" not in ModelVerdict.model_fields


def test_confidence_bounds():
    with pytest.raises(ValidationError):
        ModelVerdict(is_anomaly=True, anomaly_type="t", severity="low", confidence=1.5, reasoning="",
                     evidence_tile=1, first_tile=1, last_tile=2)


def test_reference_classes_limits_and_case():
    assert ReferenceClasses(classes=[" Backpack "]).classes == ["backpack"]
    with pytest.raises(ValidationError):
        ReferenceClasses(classes=["a", "b", "c", "d"])


def test_incident_defaults_round_trip():
    v = IncidentVerdict(is_anomaly=True, mode="semantic_action", anomaly_type="fight", severity="high",
                        confidence=0.9, reasoning="r", evidence_timestamp="00:04.500",
                        verification_status="vlm_verified")
    inc = Incident(incident_id=1, verdict=v, track_ids=[3], start_sec=4.0, peak_sec=4.5, end_sec=6.0,
                   start_timestamp="00:04.000", peak_timestamp="00:04.500", end_timestamp="00:06.000")
    assert inc.snapshot_paths == [] and inc.also_detected_by == [] and inc.similarity is None
    assert Incident.model_validate_json(inc.model_dump_json()) == inc


def test_presets():
    cfg = apply_preset(SearchConfig(), "max")
    assert cfg.fast.imgsz == 1280 and cfg.fast.half and cfg.matcher.every_k_frames == 5
    assert cfg.vlm.verifier_effort == "high" and cfg.offline_only and cfg.matcher.precision == "fp16"
    assert cfg.fast.detector_weights == "yolov8l-worldv2.pt" and cfg.semantic.sample_interval_sec == 1.0
    assert cfg.matcher.clip_model == "ViT-L-14" and cfg.vlm.max_tokens_verify == 8000
    assert apply_preset(SearchConfig(), "balanced").matcher.sim_threshold == 0.72
    fast = apply_preset(SearchConfig(), "fast")
    assert fast.fast.imgsz == 480 and fast.matcher.every_k_frames == 15 and fast.semantic.sample_interval_sec == 3.0


def test_scan_window_matches_scan_interval():
    # Back-to-back scan windows: no gap and no overlap, so short events are sampled as densely as possible.
    for name in ("fast", "balanced", "max"):
        sem = apply_preset(SearchConfig(), name).semantic
        assert sem.window_sec == sem.sample_interval_sec


def test_preset_returns_copy():
    base = SearchConfig()
    apply_preset(base, "max")
    assert base.fast.imgsz == 640 and not base.offline_only


def test_defaults_match_spec():
    cfg = SearchConfig()
    assert cfg.fast.persistence_frames == 3 and cfg.fast.cooldown_sec == 8.0
    assert cfg.matcher.every_k_frames == 10 and cfg.semantic.scan_queue_size == 4
    assert cfg.semantic.sample_interval_sec == 2.0 and cfg.process_fps == 30.0
    assert cfg.vlm.budget_usd == 2.0 and cfg.vlm.max_calls_per_minute == 30 and cfg.vlm.verify_calls_per_min == 12
    assert cfg.vlm.scan_model is None and cfg.vlm.max_retries == 1


def test_vlm_model_from_env(monkeypatch):
    monkeypatch.setenv("QWERTY_VLM_MODEL", "my-model")
    assert VLMConfig().model == "my-model"
    monkeypatch.delenv("QWERTY_VLM_MODEL")
    assert VLMConfig().model == "claude-opus-5-5"


def test_unknown_preset_rejected():
    with pytest.raises(ValueError):
        apply_preset(SearchConfig(), "ultra")
