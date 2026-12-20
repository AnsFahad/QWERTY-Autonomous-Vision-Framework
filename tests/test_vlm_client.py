"""VLMClient: call shape, failure handling, budget and rate rules, against a stub SDK client."""

from __future__ import annotations

import inspect
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

import anthropic
from qwerty.config import VLMConfig
from qwerty.schemas import ModelVerdict
from qwerty.vlm_client import FALLBACK_MODELS, PRICES, VLMClient, price_for

OMIT = object()
VERDICT = ModelVerdict(is_anomaly=True, anomaly_type="crash", severity="high", confidence=0.9, reasoning="r",
                       evidence_tile=2, first_tile=1, last_tile=3)


class StubMessages:
    def __init__(self, owner: "StubSDK") -> None:
        self.owner = owner

    # Same keyword-only shape as the SDK's beta.messages.create for the arguments the client uses.
    def create(self, *, max_tokens, messages, model, system=OMIT, output_config=OMIT,
              fallbacks=OMIT, betas=OMIT, timeout=OMIT):
        o = self.owner
        kw = {k: v for k, v in dict(max_tokens=max_tokens, messages=messages, model=model, system=system,
                                    output_config=output_config,
                                    fallbacks=fallbacks, betas=betas, timeout=timeout).items() if v is not OMIT}
        with o.lock:
            o.calls += 1
            o.last_kwargs = kw
            o.all_kwargs.append(kw)
        if o.delay:
            time.sleep(o.delay)
        mode = o.mode
        if mode == "timeout":
            raise anthropic.APITimeoutError(request=SimpleNamespace())
        if mode == "apierror":
            raise anthropic.APIStatusError("boom", response=SimpleNamespace(request=None, status_code=500,
                                                                             headers={}), body=None)
        if mode == "typeerror":
            raise TypeError("bad")
        stop_reason = {"refusal": "refusal", "max_tokens": "max_tokens"}.get(mode, "end_turn")
        details = SimpleNamespace(category="cyber") if mode == "refusal" else None
        text = "{}" if mode == "validation" else VERDICT.model_dump_json()
        content = [SimpleNamespace(type="text", text=text)] if stop_reason == "end_turn" else []
        usage = SimpleNamespace(input_tokens=o.usage[0], output_tokens=o.usage[1], iterations=o.iterations)
        return SimpleNamespace(content=content, stop_reason=stop_reason, stop_details=details,
                               usage=usage, model=o.served_model or model)


class StubSDK:
    def __init__(self) -> None:
        self.mode = "ok"
        self.calls = 0
        self.last_kwargs: dict = {}
        self.all_kwargs: list[dict] = []
        self.delay = 0.0
        self.usage = (1000, 200)
        self.iterations = None
        self.served_model: str | None = None
        self.lock = threading.Lock()
        self.beta = SimpleNamespace(messages=StubMessages(self))


@pytest.fixture
def stub_sdk() -> StubSDK:
    return StubSDK()


def _ask(vlm, lane="verify", wait_sec=0.0, images=None):
    return vlm.ask("sys", "q", images or [], ModelVerdict, "low", 30.0, lane=lane, wait_sec=wait_sec)


def test_call_shape(stub_sdk):
    vlm = VLMClient(VLMConfig(), client=stub_sdk)
    r = vlm.ask("sys", "q", [np.zeros((10, 10, 3), np.uint8)], ModelVerdict, "low", 30.0, lane="verify")
    kw = stub_sdk.last_kwargs
    assert kw["model"] == "claude-opus-5-5" and kw["max_tokens"] == 3000
    assert kw["output_config"]["effort"] == "low" and kw["fallbacks"] == "default"
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert "is_anomaly" in kw["output_config"]["format"]["schema"]["properties"]
    assert kw["betas"] == ["server-side-fallback-2026-07-01"] and kw["system"] == "sys" and kw["timeout"] == 30.0
    content = kw["messages"][0]["content"]
    assert content[0]["type"] == "image" and content[0]["source"]["media_type"] == "image/jpeg"
    assert content[-1] == {"type": "text", "text": "q"}
    assert isinstance(r.value, ModelVerdict) and r.error is None and r.cost_usd > 0
    assert r.model == "claude-opus-5-5" and r.stop_reason == "end_turn"


def test_compile_lane_uses_compile_max_tokens(stub_sdk):
    VLMClient(VLMConfig(), client=stub_sdk).ask("s", "t", [], ModelVerdict, "medium", 60, lane="compile")
    assert stub_sdk.last_kwargs["max_tokens"] == 8000


def test_kwargs_bind_to_real_sdk_signature(stub_sdk):
    VLMClient(VLMConfig(), client=stub_sdk).ask("s", "t", [], ModelVerdict, "low", 5, lane="verify")
    inspect.signature(anthropic.Anthropic(api_key="x").beta.messages.create).bind(**stub_sdk.last_kwargs)


@pytest.mark.parametrize("case,err", [("refusal", "refusal"), ("max_tokens", "truncated"), ("timeout", "timeout"),
                                      ("apierror", "api_error:APIStatusError"), ("validation", "invalid_output"),
                                      ("typeerror", "error:TypeError")])
def test_failures_degrade_to_none(stub_sdk, case, err):
    stub_sdk.mode = case
    vlm = VLMClient(VLMConfig(), client=stub_sdk)
    r = _ask(vlm)
    assert r.value is None and r.error == err
    assert vlm.last_error == err


def test_refusal_records_category(stub_sdk, tmp_path):
    stub_sdk.mode = "refusal"
    log = tmp_path / "vlm_calls.jsonl"
    _ask(VLMClient(VLMConfig(), client=stub_sdk, call_log=log))
    rec = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["error"] == "refusal" and rec["refusal_category"] == "cyber" and rec["lane"] == "verify"


def test_call_log_fields_and_no_secrets(stub_sdk, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret-value")
    log = tmp_path / "vlm_calls.jsonl"
    _ask(VLMClient(VLMConfig(), client=stub_sdk, call_log=log))
    text = log.read_text(encoding="utf-8")
    rec = json.loads(text.splitlines()[-1])
    assert {"lane", "requested_model", "served_model", "stop_reason", "input_tokens", "output_tokens",
            "cost_usd", "latency_sec", "error"} <= rec.keys()
    assert "sk-secret-value" not in text


def test_budget_blocks_call(stub_sdk):
    vlm = VLMClient(VLMConfig(budget_usd=0.01), client=stub_sdk)
    r = _ask(vlm)
    assert r.error == "budget" and r.value is None and stub_sdk.calls == 0


def test_budget_reservation_is_thread_safe(stub_sdk):
    cfg = VLMConfig(max_calls_per_minute=1000, verify_calls_per_min=500)
    probe = VLMClient(cfg, client=stub_sdk)
    worst = probe.reservation_usd("sys", "q", 0, "verify")
    cfg.budget_usd = worst * 5 + worst / 2
    # Each call settles at its worst case, so exactly five fit whatever the timing.
    in_price, out_price = PRICES["claude-opus-5-5"]
    stub_sdk.usage = (int(round((worst - 3000 * out_price / 1e6) * 1e6 / in_price)) + 1, 3000)
    stub_sdk.delay = 0.05
    vlm = VLMClient(cfg, client=stub_sdk)
    results: list = []
    threads = [threading.Thread(target=lambda: results.append(_ask(vlm))) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert stub_sdk.calls == 5
    assert sum(r.error == "budget" for r in results) == 15


def test_scan_budget_cap(stub_sdk):
    cfg = VLMConfig(budget_usd=1.0, max_calls_per_minute=1000, verify_calls_per_min=12)
    vlm = VLMClient(cfg, client=stub_sdk)
    for _ in range(500):
        if _ask(vlm, lane="scan").error == "budget":
            break
    else:
        pytest.fail("scan lane never hit its budget cap")
    assert vlm.stats()["lanes"]["scan"]["spent_usd"] <= 0.5
    assert _ask(vlm, lane="verify").error is None


def test_verify_lane_has_reserved_rate(stub_sdk):
    vlm = VLMClient(VLMConfig(), client=stub_sdk)
    for _ in range(18):
        assert _ask(vlm, lane="scan").error is None
    assert _ask(vlm, lane="scan").error == "rate_limit"
    assert _ask(vlm, lane="verify").error is None


def test_verify_waits_for_slot(stub_sdk):
    vlm = VLMClient(VLMConfig(), client=stub_sdk)
    clock = {"t": 1000.0}
    vlm._now = lambda: clock["t"]
    vlm._sleep = lambda s: clock.__setitem__("t", clock["t"] + s)
    for _ in range(12):
        assert _ask(vlm, lane="verify").error is None
    assert _ask(vlm, lane="verify").error == "rate_limit"
    clock["t"] += 1.0
    r = _ask(vlm, lane="verify", wait_sec=90.0)
    assert r.error is None and clock["t"] >= 1060.0


def test_price_by_served_model(stub_sdk):
    stub_sdk.served_model = "claude-opus-5"
    stub_sdk.usage = (1000, 1000)
    r = _ask(VLMClient(VLMConfig(), client=stub_sdk))
    assert r.model == "claude-opus-5"
    assert r.cost_usd == pytest.approx(1000 * 5 / 1e6 + 1000 * 25 / 1e6)


def test_iterations_summed_and_priced_per_model(stub_sdk):
    stub_sdk.iterations = [SimpleNamespace(input_tokens=1000, output_tokens=0, model="claude-opus-5-5"),
                           SimpleNamespace(input_tokens=1000, output_tokens=1000, model="claude-opus-5")]
    r = _ask(VLMClient(VLMConfig(), client=stub_sdk))
    assert r.input_tokens == 2000 and r.output_tokens == 1000
    assert r.cost_usd == pytest.approx(1000 * 4 / 1e6 + 1000 * 5 / 1e6 + 1000 * 25 / 1e6)


def test_unknown_model_priced_at_most_expensive_row():
    assert price_for("some-new-model") == max(PRICES.values(), key=lambda p: p[1])
    assert price_for("claude-opus-5-5") == (4.0, 20.0)


def test_no_fallbacks_for_haiku(stub_sdk):
    vlm = VLMClient(VLMConfig(scan_model="claude-haiku-5-5"), client=stub_sdk)
    _ask(vlm, lane="scan")
    kw = stub_sdk.last_kwargs
    assert kw["model"] == "claude-haiku-5-5" and "fallbacks" not in kw and "betas" not in kw
    assert "claude-haiku-5-5" not in FALLBACK_MODELS
    _ask(vlm, lane="verify")
    assert stub_sdk.last_kwargs["model"] == "claude-opus-5-5"


def test_local_only_never_calls(stub_sdk):
    vlm = VLMClient(VLMConfig(local_only=True), client=stub_sdk)
    assert vlm.available is False
    r = _ask(vlm)
    assert r.error == "local_only" and stub_sdk.calls == 0


def test_stats_per_lane(stub_sdk):
    vlm = VLMClient(VLMConfig(), client=stub_sdk)
    _ask(vlm, lane="scan")
    _ask(vlm, lane="verify")
    _ask(vlm, lane="verify")
    s = vlm.stats()
    assert s["lanes"]["verify"]["calls"] == 2 and s["lanes"]["scan"]["calls"] == 1 and s["calls"] == 3
    assert s["spent_usd"] == pytest.approx(sum(v["spent_usd"] for v in s["lanes"].values()))


def test_client_built_with_one_retry(monkeypatch):
    seen: dict = {}

    class FakeAnthropic:
        def __init__(self, **kwargs):
            seen.update(kwargs)
            self.beta = StubSDK().beta
            self.api_key = "sk-test"

    monkeypatch.setattr(anthropic, "Anthropic", FakeAnthropic)
    vlm = VLMClient(VLMConfig())
    assert seen == {}  # built lazily
    assert _ask(vlm).error is None
    assert seen["max_retries"] == 1


def test_client_creation_error_makes_unavailable(monkeypatch):
    def broken(**kwargs):
        raise RuntimeError("no credentials")

    monkeypatch.setattr(anthropic, "Anthropic", broken)
    vlm = VLMClient(VLMConfig())
    r = _ask(vlm)
    assert r.error == "unavailable" and vlm.available is False


def test_missing_credentials_are_named(monkeypatch):
    """The SDK constructs without credentials and only fails per request; say why up front instead."""
    no_creds = SimpleNamespace(api_key=None, auth_token=None, credentials=None, _credential_headers={})
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: no_creds)
    vlm = VLMClient(VLMConfig())
    r = _ask(vlm)
    assert r.error == "unavailable:no_credentials" and vlm.available is False
    assert vlm.last_error == "unavailable:no_credentials"


def test_profile_credentials_count(monkeypatch, stub_sdk):
    for creds in (dict(credentials=object()), dict(_credential_headers={"x-api-key": "k"}), dict(auth_token="t")):
        fields = dict(api_key=None, auth_token=None, credentials=None, _credential_headers={}) | creds
        monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: SimpleNamespace(**fields, beta=stub_sdk.beta))
        assert _ask(VLMClient(VLMConfig())).error is None


def test_fallback_models_reserve_a_declined_attempt_too():
    """A declined attempt and the fallback attempt are billed separately, input and output each."""
    cfg = VLMConfig(model=sorted(FALLBACK_MODELS)[0], max_tokens_verify=1000)
    worst_price = max(price_for(m) for m in FALLBACK_MODELS)
    expected = 2 * ((len("sys" + "q") / 3) * worst_price[0] + 1000 * worst_price[1]) / 1e6
    assert VLMClient(cfg).reservation_usd("sys", "q", 0, "verify") == pytest.approx(expected)
    plain = VLMConfig(model="claude-haiku-5-5", max_tokens_verify=1000)
    in_p, out_p = price_for("claude-haiku-5-5")
    assert VLMClient(plain).reservation_usd("sys", "q", 0, "verify") == pytest.approx(
        ((len("sysq") / 3) * in_p + 1000 * out_p) / 1e6)


@pytest.mark.parametrize("spent,fallback_timeout", [(4.0, 26.0), (29.0, None)])
def test_fallback_shares_the_callers_time_limit(stub_sdk, spent, fallback_timeout):
    # The caller's limit covers both models: the fallback gets what is left, and is skipped when too little is.
    create = stub_sdk.beta.messages.create
    clock = [100.0]
    timeouts = {}

    def per_model(**kw):
        timeouts[kw["model"]] = kw["timeout"]
        if kw["model"] == "claude-opus-5-5":
            clock[0] += spent
            raise anthropic.RateLimitError("quota", response=SimpleNamespace(request=None, status_code=429,
                                                                             headers={}), body=None)
        return create(**kw)

    stub_sdk.beta.messages.create = per_model
    vlm = VLMClient(VLMConfig(model="claude-opus-5-5", fallback_model="claude-sonnet-5-5"), client=stub_sdk)
    vlm._now = lambda: clock[0]
    r = _ask(vlm)
    assert timeouts["claude-opus-5-5"] == 30.0
    if fallback_timeout is None:
        assert "claude-sonnet-5-5" not in timeouts and r.error == "api_error:RateLimitError"
    else:
        assert timeouts["claude-sonnet-5-5"] == pytest.approx(fallback_timeout) and r.value == VERDICT


def test_fallback_without_a_free_call_slot_keeps_the_first_error(stub_sdk):
    def down(**kw):
        raise anthropic.RateLimitError("quota", response=SimpleNamespace(request=None, status_code=429, headers={}),
                                       body=None)

    stub_sdk.beta.messages.create = down
    vlm = VLMClient(VLMConfig(model="claude-opus-5-5", fallback_model="claude-sonnet-5-5"), client=stub_sdk)
    slots = iter([True, False])  # the first call gets a slot, the fallback does not
    vlm._acquire_slot = lambda lane, wait: next(slots)
    r = _ask(vlm)
    assert r.error == "api_error:RateLimitError" and vlm.last_error == "api_error:RateLimitError"


@pytest.mark.parametrize("cls,status", [("OverloadedError", 529), ("InternalServerError", 500),
                                        ("ServiceUnavailableError", 503), ("RateLimitError", 429)])
def test_fallback_on_default_provider_outage(stub_sdk, cls, status):
    create = stub_sdk.beta.messages.create
    seen = []

    def per_model(**kw):
        seen.append(kw["model"])
        if kw["model"] == "claude-opus-5-5":
            raise getattr(anthropic, cls)("down", response=SimpleNamespace(request=None, status_code=status,
                                                                           headers={}), body=None)
        return create(**kw)

    stub_sdk.beta.messages.create = per_model
    vlm = VLMClient(VLMConfig(model="claude-opus-5-5", fallback_model="claude-sonnet-5-5"), client=stub_sdk)
    r = _ask(vlm)
    assert r.value == VERDICT and seen == ["claude-opus-5-5", "claude-sonnet-5-5"]
