"""VLMClient on the Google provider: request shape, reply mapping, failures and credentials, against a stub."""

from __future__ import annotations

import inspect
import json
import logging
import threading
from types import SimpleNamespace
from typing import Literal

import httpx
import httpx2
import numpy as np
import pydantic
import pytest
from google.genai import errors as genai_errors
from google.genai import types as gt

import qwerty.schemas as schemas
import qwerty.vlm_client as vc
from qwerty.config import VLMConfig
from qwerty.schemas import ModelVerdict
from qwerty.vlm_client import VLMClient, price_for, provider_for

MODEL = "gemini-3.8-flash"
VERDICT = ModelVerdict(is_anomaly=True, anomaly_type="crash", severity="high", confidence=0.9, reasoning="r",
                       evidence_tile=2, first_tile=1, last_tile=3)
SUPPORTED = {"$id", "$defs", "$ref", "$anchor", "type", "format", "title", "description", "enum", "items",
             "prefixItems", "minItems", "maxItems", "minimum", "maximum", "anyOf", "oneOf", "properties",
             "additionalProperties", "required", "propertyOrdering"}


class StubModels:
    def __init__(self, owner: "StubGoogle") -> None:
        self.owner = owner

    # Same keyword-only shape as the library's models.generate_content.
    def generate_content(self, *, model, contents, config=None):
        o = self.owner
        with o.lock:
            o.calls += 1
            o.last = dict(model=model, contents=contents, config=config)
        if o.error is not None:
            raise o.error
        return o.reply(model)


class StubGoogle:
    def __init__(self) -> None:
        self.calls = 0
        self.last: dict = {}
        self.error: Exception | None = None
        self.finish = gt.FinishReason.STOP
        self.block = None
        self.text = VERDICT.model_dump_json()
        self.no_candidates = False
        self.usage = (1000, 150, 50)
        self.served: str | None = None
        self.lock = threading.Lock()
        self.models = StubModels(self)

    def reply(self, model: str) -> gt.GenerateContentResponse:
        parts = [gt.Part(text="weighing the tiles", thought=True), gt.Part(text=self.text)]
        candidates = [] if self.no_candidates else [
            gt.Candidate(content=gt.Content(role="model", parts=parts), finish_reason=self.finish)]
        feedback = gt.GenerateContentResponsePromptFeedback(block_reason=self.block) if self.block else None
        usage = gt.GenerateContentResponseUsageMetadata(prompt_token_count=self.usage[0],
                                                        candidates_token_count=self.usage[1],
                                                        thoughts_token_count=self.usage[2])
        return gt.GenerateContentResponse(candidates=candidates, prompt_feedback=feedback, usage_metadata=usage,
                                          model_version=self.served or model)


@pytest.fixture
def stub() -> StubGoogle:
    return StubGoogle()


def _vlm(stub=None, **cfg) -> VLMClient:
    return VLMClient(VLMConfig(**({"model": MODEL} | cfg)), client=stub)


def _ask(vlm, lane="verify", images=None, effort="low"):
    return vlm.ask("sys", "q", images or [], ModelVerdict, effort, 30.0, lane=lane)


def _reserved(vlm) -> float:
    return sum(vlm._reserved.values())


def test_provider_follows_the_model_id():
    assert provider_for("gemini-3.8-flash") == "google"
    assert provider_for("Gemini-4-Neon") == "google"
    assert provider_for("claude-opus-5-5") == "default"


def test_request_shape(stub):
    img = np.full((48, 64, 3), 90, np.uint8)
    r = _ask(_vlm(stub, max_tokens_verify=3000, max_retries=1), images=[img])
    assert r.error is None and r.value == VERDICT
    sent = stub.last
    assert sent["model"] == MODEL
    cfg = sent["config"]
    assert cfg.system_instruction == "sys"
    assert cfg.max_output_tokens == 3000
    assert cfg.response_mime_type == "application/json"
    assert cfg.response_json_schema["properties"].keys() == ModelVerdict.model_fields.keys()
    assert cfg.thinking_config.thinking_level == gt.ThinkingLevel.LOW
    assert cfg.http_options.timeout == 30_000
    assert cfg.http_options.retry_options.attempts == 2
    (content,) = sent["contents"]
    assert content.role == "user"
    image, text = content.parts
    assert image.inline_data.mime_type == "image/jpeg" and image.inline_data.data[:2] == b"\xff\xd8"
    assert text.text == "q"


@pytest.mark.parametrize("effort,level", [("minimal", gt.ThinkingLevel.MINIMAL), ("medium", gt.ThinkingLevel.MEDIUM),
                                          ("high", gt.ThinkingLevel.HIGH), ("xhigh", gt.ThinkingLevel.XHIGH),
                                          ("max", gt.ThinkingLevel.XHIGH), ("other", None)])
def test_effort_maps_to_thinking_level(stub, effort, level):
    _ask(_vlm(stub), effort=effort)
    thinking = stub.last["config"].thinking_config
    assert (thinking.thinking_level if thinking else None) == level


def test_usage_cost_and_served_model(stub):
    stub.served = "gemini-3.8-flash-001"
    vlm = _vlm(stub)
    r = _ask(vlm)
    in_p, out_p = price_for(MODEL)
    assert (r.input_tokens, r.output_tokens) == (1000, 200)  # thinking is billed as output
    assert r.cost_usd == pytest.approx((1000 * in_p + 200 * out_p) / 1e6)
    assert r.model == "gemini-3.8-flash-001"
    assert vlm.stats()["spent_usd"] == pytest.approx(r.cost_usd) and _reserved(vlm) == 0


def test_prices_use_the_post_promotion_rates():
    assert price_for("gemini-3.8-flash") == (1.50, 7.50)
    assert price_for("gemini-4-carbon") == (4.0, 20.0)
    assert price_for("gemini-unknown") == max(vc.PRICES.values(), key=lambda p: p[1])


def test_free_tier_models_have_their_own_price_rows():
    # Unpriced models are counted at the top rate, which stopped scans early in a $1 run.
    assert price_for("gemini-3.5-flash-lite") == (0.30, 2.50)
    assert price_for("gemini-3.7-flash") == price_for("gemini-3.8-flash")


def test_reservation_is_one_attempt_at_the_model_price():
    in_p, out_p = price_for(MODEL)
    expected = ((len("sysq") / 3) * in_p + 1000 * out_p) / 1e6
    assert _vlm(max_tokens_verify=1000).reservation_usd("sys", "q", 0, "verify") == pytest.approx(expected)


@pytest.mark.parametrize("case,err", [("blocked", "refusal"), ("safety", "refusal"), ("max_tokens", "truncated"),
                                      ("bad_json", "invalid_output"), ("no_candidates", "invalid_output")])
def test_unusable_replies_degrade_and_are_billed(stub, case, err, tmp_path):
    if case == "blocked":
        stub.block, stub.no_candidates = gt.BlockedReason.SAFETY, True
    elif case == "safety":
        stub.finish = gt.FinishReason.SAFETY
    elif case == "max_tokens":
        stub.finish = gt.FinishReason.MAX_TOKENS
    elif case == "bad_json":
        stub.text = "{}"
    else:
        stub.no_candidates = True
    vlm = VLMClient(VLMConfig(model=MODEL), client=stub, call_log=tmp_path / "calls.jsonl")
    r = _ask(vlm)
    assert (r.value, r.error) == (None, err)
    assert r.cost_usd > 0 and _reserved(vlm) == 0
    rec = json.loads((tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert rec["error"] == err
    if err == "refusal":
        assert rec["refusal_category"] == "safety"


@pytest.mark.parametrize("exc,err", [
    (genai_errors.ClientError(429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}}),
     "api_error:RateLimitError"),
    (genai_errors.ClientError(400, {"error": {"code": 400, "message": "bad", "status": "INVALID_ARGUMENT"}}),
     "api_error:ClientError"),
    (genai_errors.ServerError(503, {"error": {"code": 503, "message": "busy", "status": "UNAVAILABLE"}}),
     "api_error:ServerError"),
    (httpx.ReadTimeout("slow"), "timeout"),
    (httpx.ConnectError("down"), "api_error:ConnectError"),
])
def test_failures_degrade_and_release_the_reservation(stub, exc, err):
    stub.error = exc
    vlm = _vlm(stub)
    r = _ask(vlm)
    assert (r.value, r.error, r.cost_usd) == (None, err, 0.0)
    assert _reserved(vlm) == 0 and vlm.stats()["spent_usd"] == 0


def test_missing_key_is_named_without_building_a_client(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    def never(**kw):
        raise AssertionError("client built without a key")

    monkeypatch.setattr(vc.genai, "Client", never)
    vlm = _vlm()
    r = _ask(vlm)
    assert r.error == "unavailable:no_credentials" and vlm.available is False
    assert vlm.last_error == "unavailable:no_credentials"


def test_key_from_the_environment_is_used_and_never_logged(monkeypatch, stub, caplog, tmp_path):
    secret = "AIza-test-secret-value"
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    built = []
    monkeypatch.setattr(vc.genai, "Client", lambda **kw: built.append(kw) or stub)
    caplog.set_level(logging.DEBUG)
    vlm = VLMClient(VLMConfig(model=MODEL), call_log=tmp_path / "calls.jsonl")
    assert _ask(vlm).error is None and _ask(vlm).error is None
    assert len(built) == 1  # built once, lazily
    assert secret not in caplog.text and secret not in (tmp_path / "calls.jsonl").read_text(encoding="utf-8")


def test_client_build_failure_makes_the_provider_unavailable(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")

    def broken(**kw):
        raise ValueError("bad options")

    monkeypatch.setattr(vc.genai, "Client", broken)
    vlm = _vlm()
    assert _ask(vlm).error == "unavailable" and vlm.available is False


def test_scan_lane_on_google_leaves_the_main_lane_alone(monkeypatch):
    """A missing Google key fails only the lanes that use a Google model."""
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    sent = []

    def create(**kw):
        sent.append(kw)
        usage = SimpleNamespace(input_tokens=10, output_tokens=5, iterations=None)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=VERDICT.model_dump_json())],
                               stop_reason="end_turn", stop_details=None, usage=usage, model=kw["model"])

    default = SimpleNamespace(api_key="k", auth_token=None, credentials=None, _credential_headers={},
                              beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    monkeypatch.setattr(vc.anthropic, "Anthropic", lambda **kw: default)
    vlm = VLMClient(VLMConfig(model="claude-haiku-5-5", scan_model=MODEL))
    assert _ask(vlm, lane="scan").error == "unavailable:no_credentials"
    assert vlm.available is True
    r = _ask(vlm, lane="verify")
    assert r.error is None and r.value == VERDICT and sent[0]["model"] == "claude-haiku-5-5"


def _walk(node, in_names=False):
    """Yield every schema object (dict) in a JSON schema, skipping the name level of properties and $defs."""
    if isinstance(node, dict):
        if not in_names:
            yield node
        for key, value in node.items():
            if in_names:
                yield from _walk(value)
            elif key in ("properties", "$defs"):
                yield from _walk(value, in_names=True)
            elif isinstance(value, (dict, list)):
                yield from _walk(value)
    elif isinstance(node, list):
        for item in node:
            yield from _walk(item)


def _project_models():
    return [c for c in vars(schemas).values()
            if inspect.isclass(c) and issubclass(c, pydantic.BaseModel) and c.__module__ == schemas.__name__]


class _Inner(pydantic.BaseModel):
    a: int = 1


class _Outer(pydantic.BaseModel):
    inner: _Inner = pydantic.Field(description="nested")
    kind: Literal["x"] = "x"
    names: list[str] = pydantic.Field(default_factory=list, min_length=1)


@pytest.mark.parametrize("model", _project_models() + [_Outer], ids=lambda m: m.__name__)
def test_schema_uses_only_supported_keywords(model):
    reduced = vc._google_schema(model)
    for node in _walk(reduced):
        assert set(node) <= SUPPORTED, set(node) - SUPPORTED
        if "$ref" in node:
            assert all(k.startswith("$") for k in node), node


def test_schema_keeps_constants_as_enums():
    props = vc._google_schema(_Outer)["properties"]
    assert props["kind"]["enum"] == ["x"]
    assert props["inner"] == {"$ref": "#/$defs/_Inner"}
    assert props["names"]["minItems"] == 1


def test_an_unreadable_reply_degrades_and_bills_the_reservation(stub):
    """A reply the client cannot read must not raise; its cost is unknown, so the reservation is spent."""
    odd = SimpleNamespace(model_version=MODEL, usage_metadata=None, prompt_feedback=None, candidates=[
        SimpleNamespace(finish_reason=None, content=SimpleNamespace(parts=[SimpleNamespace(text=b"{}", thought=False)]))])
    stub.reply = lambda model: odd
    vlm = _vlm(stub)
    reserve = vlm.reservation_usd("sys", "q", 0, "verify")
    r = _ask(vlm)
    assert (r.value, r.error) == (None, "invalid_output")
    assert _reserved(vlm) == 0 and vlm.stats()["spent_usd"] == pytest.approx(reserve)


def test_an_api_error_logs_its_code_and_status(stub, caplog):
    stub.error = genai_errors.ServerError(503, {"error": {"code": 503, "message": "busy", "status": "UNAVAILABLE"}})
    assert _ask(_vlm(stub)).error == "api_error:ServerError"
    assert "503 UNAVAILABLE" in caplog.text


def test_automatic_function_calling_is_off(stub):
    """No tools are ever sent; leaving it on makes the library log a line on every call."""
    _ask(_vlm(stub))
    assert stub.last["config"].automatic_function_calling.disable is True


@pytest.mark.parametrize("exc,err", [
    (httpx2.ReadTimeout("slow"), "timeout"),
    (httpx2.ConnectTimeout("slow"), "timeout"),
    (httpx2.ConnectError("down"), "api_error:ConnectError"),
])
def test_the_librarys_transport_errors_are_classified(stub, exc, err, caplog):
    stub.error = exc
    assert _ask(_vlm(stub)).error == err
    assert "unexpected" not in caplog.text


@pytest.mark.parametrize("exc", [httpx2.LocalProtocolError("Illegal header value b'SECRET\\nKEY'"),
                                 ValueError("bad header SECRET")])
def test_error_text_is_never_logged(stub, exc, caplog, tmp_path):
    """A broken key makes the transport quote it in the exception message."""
    stub.error = exc
    vlm = VLMClient(VLMConfig(model=MODEL), client=stub, call_log=tmp_path / "calls.jsonl")
    r = _ask(vlm)
    assert type(exc).__name__ in r.error
    assert "SECRET" not in caplog.text + (tmp_path / "calls.jsonl").read_text(encoding="utf-8")


class PerModelStub(StubGoogle):
    """Fails the models in `failing` with `error`; answers the others."""

    def __init__(self, failing: set[str], error: Exception) -> None:
        super().__init__()
        self.failing, self.fail_error, self.models_called = failing, error, []
        outer = self

        class Models:
            def generate_content(self, *, model, contents, config=None):
                outer.models_called.append(model)
                if model in outer.failing:
                    raise outer.fail_error
                return outer.reply(model)

        self.models = Models()


QUOTA = genai_errors.ClientError(429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}})


@pytest.mark.parametrize("exc", [QUOTA, genai_errors.ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE"}}),
                                 httpx.ReadTimeout("slow")])
def test_fallback_model_answers_when_the_first_is_out_of_quota(exc, tmp_path):
    stub = PerModelStub({MODEL}, exc)
    log_path = tmp_path / "calls.jsonl"
    vlm = VLMClient(VLMConfig(model=MODEL, fallback_model="gemini-3.5-flash-lite"), client=stub, call_log=log_path)
    r = _ask(vlm)
    assert r.value == VERDICT and r.error is None and r.model == "gemini-3.5-flash-lite"
    assert stub.models_called == [MODEL, "gemini-3.5-flash-lite"]
    lines = [json.loads(x) for x in log_path.read_text().splitlines()]
    assert [x["requested_model"] for x in lines] == [MODEL, "gemini-3.5-flash-lite"] and lines[0]["error"]
    assert _reserved(vlm) == 0


def test_no_fallback_unless_configured_or_for_model_answers(stub):
    two = PerModelStub({MODEL}, QUOTA)
    r = _ask(VLMClient(VLMConfig(model=MODEL), client=two))
    assert r.error == "api_error:RateLimitError" and two.models_called == [MODEL]
    # A refusal or a bad answer is the model's verdict on this request, not an outage: no second model.
    stub.text = "not json"
    vlm = VLMClient(VLMConfig(model=MODEL, fallback_model="gemini-3.5-flash-lite"), client=stub)
    assert _ask(vlm).error == "invalid_output" and stub.calls == 1
    # The fallback is the same model: nothing to retry.
    same = PerModelStub({MODEL}, QUOTA)
    _ask(VLMClient(VLMConfig(model=MODEL, fallback_model=MODEL), client=same))
    assert same.models_called == [MODEL]


def test_fallback_model_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("QWERTY_VLM_FALLBACK_MODEL", "gemini-3.5-flash-lite")
    assert VLMConfig().fallback_model == "gemini-3.5-flash-lite"
    monkeypatch.delenv("QWERTY_VLM_FALLBACK_MODEL")
    assert VLMConfig().fallback_model is None


def test_fallback_without_credentials_keeps_the_first_error(monkeypatch):
    stub = PerModelStub({MODEL}, QUOTA)
    monkeypatch.setattr(VLMClient, "_build_google", lambda self: (stub, ""))
    monkeypatch.setattr(VLMClient, "_build_default", lambda self: (None, "unavailable:no_credentials"))
    vlm = VLMClient(VLMConfig(model=MODEL, fallback_model="claude-sonnet-5-5"))
    r = _ask(vlm)
    assert r.value is None and r.error == "api_error:RateLimitError"
    assert vlm.last_error == "api_error:RateLimitError" and vlm.available
