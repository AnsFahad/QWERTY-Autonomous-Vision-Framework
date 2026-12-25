"""Prompt compiler: VLM path, post-validation and the deterministic keyword fallback."""

import pytest

from qwerty.compiler import COMPILER_SYSTEM, VEHICLES, MissingZoneError, asks_for_count, compile_prompt, keyword_plan
from qwerty.config import VLMConfig
from qwerty.schemas import CompiledPlan, FastRule, RuleType
from qwerty.vlm_client import VLMResult
from typing import get_args


def _compiled(**kw):
    base = dict(yolo_classes=["person"], fast_rules=[], needs_semantic_scan=True, vlm_rubric="r",
                event_labels=["fight"])
    base.update(kw)
    return CompiledPlan(**base)


def _fail(error):
    return VLMResult(None, error, None, None, 0, 0, 0.0, 0.0)


def test_llm_plan_used(fake_vlm):
    fake_vlm.queue(_compiled())
    p = compile_prompt("two people fighting", fake_vlm, VLMConfig())
    assert p.source == "llm" and p.prompt == "two people fighting"
    req = fake_vlm.requests[0]
    assert req.effort == "medium" and req.lane == "compile" and req.schema is CompiledPlan
    assert req.system == COMPILER_SYSTEM and "two people fighting" in req.text


def test_fallback_when_vlm_fails(fake_vlm):
    fake_vlm.queue(_fail("timeout"))
    p = compile_prompt("car collision", fake_vlm, VLMConfig())
    assert p.source == "keyword_fallback" and p.source_reason == "timeout"
    assert "car" in p.yolo_classes and [r.type for r in p.fast_rules] == ["collision_ttc"]


def test_compiler_receives_zone_names(fake_vlm):
    fake_vlm.queue(_compiled())
    compile_prompt("someone on the dock", fake_vlm, VLMConfig(), zones=["dock"])
    assert "dock" in fake_vlm.requests[0].text


def test_unknown_zone_rebound_when_single_zone(fake_vlm):
    fake_vlm.queue(_compiled(fast_rules=[FastRule(type="zone_entry", subject="person", zone="restricted")],
                             needs_semantic_scan=False, event_labels=["intrusion"]))
    p = compile_prompt("person in restricted area", fake_vlm, VLMConfig(), zones=["dock"])
    assert p.fast_rules[0].zone == "dock"


def test_unknown_zone_dropped_when_ambiguous(fake_vlm):
    fake_vlm.queue(_compiled(fast_rules=[FastRule(type="zone_entry", subject="person", zone="restricted"),
                                         FastRule(type="object_presence", subject="person")],
                             event_labels=["intrusion"]))
    p = compile_prompt("person in restricted area", fake_vlm, VLMConfig(), zones=["dock", "gate"])
    assert [r.type for r in p.fast_rules] == ["object_presence"]
    assert "restricted" in p.source_reason


def test_llm_zone_rule_without_zones_raises(fake_vlm):
    fake_vlm.queue(_compiled(fast_rules=[FastRule(type="zone_entry", subject="person", zone="restricted")],
                             event_labels=["intrusion"]))
    with pytest.raises(MissingZoneError, match="--zone NAME=x,y;x,y;x,y"):
        compile_prompt("person in restricted area", fake_vlm, VLMConfig())


def test_missing_subject_class_added(fake_vlm):
    fake_vlm.queue(_compiled(fast_rules=[FastRule(type="proximity_interaction", subject="knife", other="person")]))
    p = compile_prompt("a knife near someone", fake_vlm, VLMConfig())
    assert "knife" in p.yolo_classes and "person" in p.yolo_classes


def test_rule_without_label_gets_first_event_label(fake_vlm):
    fake_vlm.queue(_compiled(fast_rules=[FastRule(type="object_presence", subject="person"),
                                         FastRule(type="object_presence", subject="person", label="crowd")],
                             event_labels=["Fight", "crowd"]))
    p = compile_prompt("fight", fake_vlm, VLMConfig())
    assert [r.label for r in p.fast_rules] == ["fight", "crowd"]


def test_vlm_exception_degrades(fake_vlm):
    fake_vlm.queue(RuntimeError("boom"))
    p = compile_prompt("car crash", fake_vlm, VLMConfig())
    assert p.source == "keyword_fallback" and p.source_reason == "error:RuntimeError"


def test_no_client_means_no_call():
    p = compile_prompt("car crash", None, VLMConfig())
    assert p.source == "keyword_fallback" and p.source_reason == "unavailable"


def test_local_only_uses_fallback_without_call(fake_vlm):
    p = compile_prompt("car crash", fake_vlm, VLMConfig(local_only=True))
    assert p.source == "keyword_fallback" and p.source_reason == "local_only" and fake_vlm.requests == []


def test_unavailable_client_not_called(fake_vlm):
    fake_vlm.available = False
    p = compile_prompt("car crash", fake_vlm, VLMConfig())
    assert p.source == "keyword_fallback" and fake_vlm.requests == []


def test_online_fallback_keeps_scans_for_collisions(fake_vlm):
    # The prompt call was rate-limited but the VLM is reachable: scans still back up the strict collision rule.
    fake_vlm.queue(_fail("api_error:RateLimitError"))
    p = compile_prompt("car collision", fake_vlm, VLMConfig())
    assert p.source == "keyword_fallback" and p.needs_semantic_scan
    fake_vlm.queue(RuntimeError("boom"))
    assert compile_prompt("car crash", fake_vlm, VLMConfig()).needs_semantic_scan
    # No VLM at all: offline scans would only report noise, so they stay off.
    assert not compile_prompt("car crash", fake_vlm, VLMConfig(local_only=True)).needs_semantic_scan
    fake_vlm.available = False
    assert not compile_prompt("car crash", fake_vlm, VLMConfig()).needs_semantic_scan
    # Other plans keep their own choice.
    fake_vlm.available = True
    fake_vlm.queue(_fail("api_error:RateLimitError"))
    assert not compile_prompt("person entering zone", fake_vlm, VLMConfig(), zones=["dock"]).needs_semantic_scan


def test_fallback_collision_matches_inflections():
    p = keyword_plan("the cars crashed")
    assert [r.type for r in p.fast_rules] == ["collision_ttc"] and p.event_labels == ["collision"]
    assert p.fast_rules[0].label == "collision" and not p.needs_semantic_scan
    assert set(p.yolo_classes) == {"car", "truck", "bus", "motorcycle"}


def test_fallback_helmet():
    p = keyword_plan("worker without a hard hat")
    assert {"person", "helmet"} <= set(p.yolo_classes) and p.needs_semantic_scan
    r = p.fast_rules[0]
    assert (r.type, r.subject, r.other, r.label) == ("missing_attribute", "person", "helmet", "missing helmet")


def test_fallback_zone_with_zones():
    p = keyword_plan("trespassing at night", zones=["dock", "gate"])
    zr = [r for r in p.fast_rules if r.type == "zone_entry"]
    assert [r.zone for r in zr] == ["dock", "gate"] and p.event_labels == ["zone entry"]


def test_fallback_abandoned_bag():
    p = keyword_plan("an unattended suitcase in the hall")
    assert {"backpack", "handbag", "suitcase", "person"} <= set(p.yolo_classes)
    ab = [r for r in p.fast_rules if r.type == "abandoned_object"]
    assert {r.subject for r in ab} == {"backpack", "handbag", "suitcase"} and all(r.other == "person" for r in ab)
    assert "abandoned bag" in p.event_labels and p.needs_semantic_scan


def test_fallback_behaviour_prompt():
    p = keyword_plan("a man attacking or killing someone")
    assert p.needs_semantic_scan and "person" in p.yolo_classes and "knife" in p.yolo_classes
    types = [r.type for r in p.fast_rules]
    assert "proximity_interaction" in types and "rapid_velocity_spike" in types
    assert p.event_labels[0] == "attack"


def test_fallback_theft_label():
    p = keyword_plan("shoplifting in aisle 3")
    assert p.event_labels == ["theft"] and "knife" not in p.yolo_classes


def test_fallback_coco_class():
    p = keyword_plan("find the red trucks and a dog")
    assert {"truck", "dog"} <= set(p.yolo_classes)
    assert {r.subject for r in p.fast_rules if r.type == "object_presence"} == {"truck", "dog"}


def test_fallback_unknown_words():
    p = keyword_plan("quelque chose d'étrange")
    assert p.yolo_classes == ["person", "car"] and p.needs_semantic_scan
    assert [r.type for r in p.fast_rules] == ["object_presence"] and p.event_labels == ["event"]


def test_area_word_adds_no_zone_rule():
    assert not any(r.type == "zone_entry" for r in keyword_plan("cars entering the parking area").fast_rules)


def test_vehicle_zone_prompt_watches_vehicles_not_people():
    p = keyword_plan("vehicle enters the restricted zone", zones=["dock"])
    zr = [r for r in p.fast_rules if r.type == "zone_entry"]
    assert {r.subject for r in zr} == set(VEHICLES) and {r.zone for r in zr} == {"dock"}
    assert p.yolo_classes == VEHICLES


def test_named_vehicle_zone_prompt_watches_only_that_vehicle():
    p = keyword_plan("car entering the restricted zone", zones=["dock"])
    assert [(r.type, r.subject, r.zone) for r in p.fast_rules] == [("zone_entry", "car", "dock")]
    assert p.yolo_classes == ["car"]


def test_zone_prompt_naming_people_and_vehicles_watches_both():
    p = keyword_plan("a person or a truck in the restricted zone", zones=["dock"])
    assert {r.subject for r in p.fast_rules if r.type == "zone_entry"} == {"person", "truck"}


def test_counting_prompts_are_recognised():
    for prompt in ("how many cars are there in the video", "Count the people", "total number of trucks"):
        assert asks_for_count(prompt), prompt
    for prompt in ("car collision", "a red car", "a fight at the counter", "a number plate"):
        assert not asks_for_count(prompt), prompt


def test_zone_prompt_without_zone_raises():
    with pytest.raises(MissingZoneError, match="--zone NAME=x,y;x,y;x,y"):
        keyword_plan("person in restricted area")


def test_system_prompt_covers_every_rule_type():
    for rule_type in get_args(RuleType):
        assert rule_type in COMPILER_SYSTEM
    assert "needs_semantic_scan" in COMPILER_SYSTEM and "public-safety" in COMPILER_SYSTEM


@pytest.mark.parametrize("mode", ["dashcam", "cctv"])
def test_collision_rule_without_a_known_vehicle_class_gets_vehicles(fake_vlm, mode):
    from qwerty.rules import RuleEngine

    fake_vlm.queue(_compiled(yolo_classes=["vehicle"], needs_semantic_scan=False, event_labels=["crash"],
                             fast_rules=[FastRule(type="collision_ttc", subject="vehicle", label="crash")]))
    p = compile_prompt("two vehicles crash", fake_vlm, VLMConfig())
    assert p.source == "llm" and "car" in p.yolo_classes and "vehicle" in p.yolo_classes
    RuleEngine(p, {}, 30.0, (640, 480), mode)  # raised "collision_ttc needs at least one vehicle class"


def test_duplicate_collision_rules_are_merged(fake_vlm):
    """Each collision rule watches every vehicle class, so a second one would report the same crash again."""
    fake_vlm.queue(_compiled(yolo_classes=["car", "truck"], needs_semantic_scan=False, event_labels=["crash"],
                             fast_rules=[FastRule(type="collision_ttc", subject="car", label="car crash"),
                                         FastRule(type="collision_ttc", subject="truck", label="truck crash"),
                                         FastRule(type="object_presence", subject="truck", label="truck")]))
    p = compile_prompt("car or truck crash", fake_vlm, VLMConfig())
    assert [r.type for r in p.fast_rules] == ["collision_ttc", "object_presence"]
    assert p.fast_rules[0].label == "car crash" and "truck" in p.yolo_classes
    assert "duplicate collision_ttc" in p.source_reason


def test_invented_zone_is_dropped_for_rules_that_work_anywhere(fake_vlm):
    """The model was told there are no zones; a dwell rule still works without one, so it degrades."""
    fake_vlm.queue(_compiled(fast_rules=[FastRule(type="dwell_time", subject="person", zone="lobby")]))
    p = compile_prompt("someone loitering", fake_vlm, VLMConfig())
    assert [(r.type, r.zone) for r in p.fast_rules] == [("dwell_time", None)]
    assert "zone 'lobby'" in p.source_reason


def test_invented_zone_on_zone_entry_still_needs_a_zone(fake_vlm):
    fake_vlm.queue(_compiled(fast_rules=[FastRule(type="zone_entry", subject="person", zone="lobby")]))
    with pytest.raises(MissingZoneError):
        compile_prompt("someone enters the lobby", fake_vlm, VLMConfig())


def test_a_compiled_collision_plan_always_keeps_the_scans(fake_vlm):
    # Real runs on one CCTV crash clip: the model set needs_semantic_scan true once and false three times,
    # and the strict collision rule alone missed the crash every time the scans were off.
    fake_vlm.queue(_compiled(yolo_classes=["car", "truck"], needs_semantic_scan=False, event_labels=["collision"],
                             fast_rules=[FastRule(type="collision_ttc", subject="car", label="collision")]))
    assert compile_prompt("car collision", fake_vlm, VLMConfig()).needs_semantic_scan
    # Plans without a collision rule keep the model's choice.
    fake_vlm.queue(_compiled(yolo_classes=["car"], needs_semantic_scan=False, event_labels=["car"],
                             fast_rules=[FastRule(type="object_presence", subject="car", label="car")]))
    assert not compile_prompt("a red car", fake_vlm, VLMConfig()).needs_semantic_scan
