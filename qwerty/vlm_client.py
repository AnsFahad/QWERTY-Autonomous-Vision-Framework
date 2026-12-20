"""The only module that calls the VLM API.

Every call is structured-output, budgeted and rate-limited per lane, and never raises: any failure
comes back as a VLMResult with value None and an error code, so callers can degrade to
`unverified_deterministic_fallback`.

Two providers: the default one, and Google (AI Studio) for model ids that start with "gemini". Each lane
uses the provider of its model, with the same budget, rate limits and failure handling.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, Literal, TypeVar, get_args

import cv2
import httpx
import numpy as np
import pydantic

from qwerty.config import VLMConfig

try:
    import anthropic
except ImportError:  # the client then reports itself unavailable
    anthropic = None  # type: ignore[assignment]

try:
    from google import genai
    from google.genai import errors as genai_errors
    from google.genai import types as genai_types
except ImportError:  # lanes on a Google model then report themselves unavailable
    genai = genai_errors = genai_types = None  # type: ignore[assignment]

try:
    import httpx2  # what the Google library sends requests with; its errors are not httpx errors
except ImportError:
    httpx2 = None  # type: ignore[assignment]

_HTTP_LIBS = tuple(lib for lib in (httpx, httpx2) if lib is not None)
HTTP_TIMEOUTS = tuple(lib.TimeoutException for lib in _HTTP_LIBS)
HTTP_ERRORS = tuple(lib.HTTPError for lib in _HTTP_LIBS)

log = logging.getLogger(__name__)

T = TypeVar("T")
Lane = Literal["compile", "classify", "verify", "scan"]
LANES: tuple[str, ...] = get_args(Lane)
Provider = Literal["default", "google"]

# USD per million (input, output) tokens. Google rows are the paid rates after the 2026 promotion ends;
# free-tier calls are counted at these rates too, so the budget errs high.
PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-5": (5.0, 25.0),
    "gemini-3.8-flash": (1.50, 7.50),
    "gemini-3.7-flash": (1.50, 7.50),  # retired; served by 3.8 Flash
    "gemini-3.6-flash": (1.50, 7.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-4-neon": (3.0, 15.0),
    "gemini-4-carbon": (4.0, 20.0),
}
FALLBACK_MODELS: frozenset[str] = frozenset({"claude-opus-5-5", "claude-sonnet-5-5"})
FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Errors that say the model is unavailable right now, so a configured fallback model is asked once.
# Errors that say the model is out of quota or down right now (both SDKs' class names), not that the
# request is wrong: only these are worth asking the fallback model.
RETRY_ON_FALLBACK = frozenset({"timeout"} | {f"api_error:{name}" for name in (
    "RateLimitError", "ServerError", "InternalServerError", "OverloadedError", "ServiceUnavailableError",
    "GatewayTimeoutError", "DeadlineExceededError", "APIConnectionError")})
MIN_FALLBACK_SEC = 3.0  # less time than this left of the caller's limit: the fallback model is not asked

IMAGE_TOKEN_ESTIMATE = 1600
JPEG_QUALITY = 90
RATE_WINDOW_SEC = 60.0
RATE_POLL_SEC = 0.25

GOOGLE_MODEL_PREFIX = "gemini"
GOOGLE_KEY_VARS = ("GOOGLE_API_KEY", "GEMINI_API_KEY")
GOOGLE_THINKING = {"minimal": "MINIMAL", "low": "LOW", "medium": "MEDIUM", "high": "HIGH", "xhigh": "XHIGH",
                   "max": "XHIGH"}
# Finish and block reasons that mean the model declined or was stopped by a content filter.
GOOGLE_REFUSALS = frozenset({"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION", "IMAGE_SAFETY",
                             "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION", "MODEL_ARMOR", "JAILBREAK"})
# JSON-schema keywords the Google API accepts in `response_json_schema`.
GOOGLE_SCHEMA_KEYS = frozenset({"$id", "$defs", "$ref", "$anchor", "type", "format", "title", "description", "enum",
                                "items", "prefixItems", "minItems", "maxItems", "minimum", "maximum", "anyOf",
                                "oneOf", "properties", "additionalProperties", "required", "propertyOrdering"})


def provider_for(model: str) -> Provider:
    return "google" if model.lower().startswith(GOOGLE_MODEL_PREFIX) else "default"


def price_for(model: str | None) -> tuple[float, float]:
    """Price row for a model ID: exact, else longest matching prefix, else the most expensive row."""
    if model:
        if model in PRICES:
            return PRICES[model]
        matches = [k for k in PRICES if model.startswith(k)]
        if matches:
            return PRICES[max(matches, key=len)]
    return max(PRICES.values(), key=lambda p: p[1])


@dataclass
class VLMResult(Generic[T]):
    value: T | None
    error: str | None
    model: str | None
    stop_reason: str | None
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_sec: float


def _jpeg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buf.tobytes()


def _encode_image(img: np.ndarray) -> dict[str, Any]:
    data = base64.standard_b64encode(_jpeg(img)).decode("ascii")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}


def _google_schema(schema: Any) -> dict:
    """JSON schema of `schema`, reduced to the keywords the Google API accepts."""
    return _reduce_schema(pydantic.TypeAdapter(schema).json_schema())


def _reduce_schema(node: Any) -> Any:
    if isinstance(node, list):
        return [_reduce_schema(item) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:  # nothing but $-keywords may sit beside a reference
        return {k: v for k, v in node.items() if k.startswith("$")}
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key == "const":
            out.setdefault("enum", [value])
        elif key in ("properties", "$defs"):
            out[key] = {name: _reduce_schema(sub) for name, sub in value.items()}
        elif key in ("enum", "required", "propertyOrdering"):
            out[key] = value
        elif key in GOOGLE_SCHEMA_KEYS:
            out[key] = _reduce_schema(value)
    return out


def _enum_name(value: Any) -> str | None:
    if value is None:
        return None
    return getattr(value, "name", None) or str(value)


def _validate(text: str, schema: type[T]) -> T | None:
    try:
        return pydantic.TypeAdapter(schema).validate_json(text)
    except pydantic.ValidationError:
        return None


def _has_credentials(client: object) -> bool:
    """Whether the SDK found an API key, a token, or a signed-in profile (environment or disk)."""
    return any(getattr(client, name, None) for name in ("api_key", "auth_token", "credentials",
                                                        "_credential_headers"))


class VLMClient:
    def __init__(self, cfg: VLMConfig, client: object | None = None, call_log: Path | None = None) -> None:
        self.cfg = cfg
        self._client = client  # injected: used for every provider
        self._clients: dict[str, object] = {}
        self._unavailable: dict[str, str] = {}
        self.call_log = Path(call_log) if call_log else None
        # False once the main model's provider cannot be used; a scan-only provider fails just its lane.
        self.available = not cfg.local_only
        self.last_error: str | None = None
        self._lock = threading.Lock()
        self._log_lock = threading.Lock()
        self._spent = {lane: 0.0 for lane in LANES}
        self._reserved = {lane: 0.0 for lane in LANES}
        self._calls = {lane: 0 for lane in LANES}
        self._windows: dict[str, deque[float]] = {"scan": deque(), "priority": deque()}
        # Injectable for tests.
        self._now = time.monotonic
        self._sleep = time.sleep

    # ---------------------------------------------------------------- public

    def ask(self, system: str, text: str, images: list[np.ndarray], schema: type[T], effort: str,
            timeout_sec: float, lane: Lane, wait_sec: float = 0.0) -> VLMResult[T]:
        model = self._model_for(lane)
        started = self._now()
        result = self._ask_model(model, system, text, images, schema, effort, timeout_sec, lane, wait_sec)
        fallback = self.cfg.fallback_model
        # The caller's limit covers both models, so a fallback never doubles the wait.
        left = timeout_sec + wait_sec - (self._now() - started)
        if (result.value is None and fallback and fallback != model and result.error in RETRY_ON_FALLBACK
                and left >= MIN_FALLBACK_SEC):
            # An outage or a used-up quota on one model, not a verdict on the request: ask the other model once.
            log.warning("VLM %s failed (%s); asking %s", model, result.error, fallback)
            second = self._ask_model(fallback, system, text, images, schema, effort, min(timeout_sec, left), lane,
                                     0.0)
            if second.value is None and (second.error or "").startswith(
                    ("unavailable", "local_only", "budget", "rate_limit")):
                # The fallback could not even be asked (no credentials, budget, no free call slot in time):
                # the first error is the real one.
                self.last_error = result.error
                return result
            result = second
        return result

    def _ask_model(self, model: str, system: str, text: str, images: list[np.ndarray], schema: type[T],
                   effort: str, timeout_sec: float, lane: Lane, wait_sec: float) -> VLMResult[T]:
        if self.cfg.local_only:
            return self._fail("local_only", model)
        provider = provider_for(model)
        client = self._get_client(provider)
        if client is None:
            return self._fail(self._unavailable.get(provider, "unavailable"), model)

        reserve = self.reservation_usd(system, text, len(images), lane, model)
        if not self._reserve(lane, reserve):
            return self._fail("budget", model)
        if not self._acquire_slot(lane, wait_sec):
            self._release(lane, reserve)
            return self._fail("rate_limit", model)

        max_tokens = self.cfg.max_tokens_compile if lane == "compile" else self.cfg.max_tokens_verify
        start = time.monotonic()
        try:
            if provider == "google":
                request = self._google_request(model, system, text, images, schema, effort, timeout_sec,
                                               max_tokens)
                send = client.models.generate_content  # type: ignore[attr-defined]
            else:
                request = self._default_request(model, system, text, images, schema, effort, timeout_sec,
                                                max_tokens)
                # `create`, not `parse`: `parse` validates the text before returning, which loses the stop
                # reason and the usage of a cut-off or refused reply.
                send = client.beta.messages.create  # type: ignore[attr-defined]
            with self._lock:
                self._calls[lane] += 1
            response = send(**request)
        except Exception as exc:  # noqa: BLE001 - every failure degrades
            self._release(lane, reserve)
            error = self._classify(exc)
            result: VLMResult[T] = VLMResult(None, error, model, None, 0, 0, 0.0, time.monotonic() - start)
            self.last_error = error
            self._write_log(lane, model, result, None)
            return result

        latency = time.monotonic() - start
        read = self._read_google if provider == "google" else self._read_default
        try:
            served, stop_reason, category, value, error, (in_tok, out_tok, cost) = read(response, model, schema)
        except Exception as exc:  # noqa: BLE001 - an unreadable reply degrades; its cost is unknown
            log.warning("unreadable VLM reply: %s", type(exc).__name__)
            served, stop_reason, category, value, error = model, None, None, None, "invalid_output"
            in_tok, out_tok, cost = 0, 0, reserve
        self._settle(lane, reserve, cost)
        if error:
            self.last_error = error
        result = VLMResult(value, error, served, stop_reason, in_tok, out_tok, cost, latency)
        self._write_log(lane, model, result, category)
        return result

    def reservation_usd(self, system: str, text: str, n_images: int, lane: Lane, model: str | None = None) -> float:
        """Worst-case cost of one call, reserved before it is sent."""
        model = model or self._model_for(lane)
        in_price, out_price = price_for(model)
        attempts = 1
        if model in FALLBACK_MODELS:
            # A declined attempt and the fallback that serves the reply are billed separately.
            attempts = 2
            in_price = max(price_for(m)[0] for m in FALLBACK_MODELS)
            out_price = max(price_for(m)[1] for m in FALLBACK_MODELS)
        in_tokens = IMAGE_TOKEN_ESTIMATE * n_images + len(system + text) / 3
        max_tokens = self.cfg.max_tokens_compile if lane == "compile" else self.cfg.max_tokens_verify
        return attempts * (in_tokens * in_price + max_tokens * out_price) / 1e6

    def stats(self) -> dict:
        with self._lock:
            lanes = {lane: {"calls": self._calls[lane], "spent_usd": self._spent[lane]} for lane in LANES}
            return {"lanes": lanes, "calls": sum(self._calls.values()), "spent_usd": sum(self._spent.values())}

    # --------------------------------------------------------------- helpers

    def _model_for(self, lane: str) -> str:
        if lane == "scan" and self.cfg.scan_model:
            return self.cfg.scan_model
        return self.cfg.model

    def _get_client(self, provider: Provider) -> object | None:
        if self._client is not None:
            return self._client
        with self._lock:
            if provider in self._unavailable:
                return None
            client = self._clients.get(provider)
            if client is None:
                build = self._build_google if provider == "google" else self._build_default
                client, reason = build()
                if client is None:
                    self._unavailable[provider] = self.last_error = reason
                    if provider == provider_for(self.cfg.model):
                        self.available = False
                    return None
                self._clients[provider] = client
            return client

    def _build_default(self) -> tuple[object | None, str]:
        try:
            if anthropic is None:
                raise ImportError("VLM SDK not installed")
            client = anthropic.Anthropic(max_retries=self.cfg.max_retries)
        except Exception as exc:  # noqa: BLE001
            log.warning("VLM client unavailable: %s", type(exc).__name__)
            return None, "unavailable"
        if not _has_credentials(client):
            # The SDK builds a client without credentials and only fails per request.
            log.warning("VLM client unavailable: no API key or signed-in profile found")
            return None, "unavailable:no_credentials"
        return client, ""

    def _build_google(self) -> tuple[object | None, str]:
        if genai is None:
            log.warning("Google VLM client unavailable: google-genai is not installed")
            return None, "unavailable"
        if not any(os.environ.get(name, "").strip() for name in GOOGLE_KEY_VARS):
            log.warning("Google VLM client unavailable: set %s or %s", *GOOGLE_KEY_VARS)
            return None, "unavailable:no_credentials"
        try:
            # The library reads the key from the environment itself.
            return genai.Client(), ""
        except Exception as exc:  # noqa: BLE001
            log.warning("Google VLM client unavailable: %s", type(exc).__name__)
            return None, "unavailable"

    # ------------------------------------------------------- default provider

    def _default_request(self, model: str, system: str, text: str, images: list[np.ndarray], schema: Any,
                         effort: str, timeout_sec: float, max_tokens: int) -> dict[str, Any]:
        content: list[dict[str, Any]] = [_encode_image(img) for img in images]
        content.append({"type": "text", "text": text})
        kwargs: dict[str, Any] = dict(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": content}],
            output_config={"effort": effort,
                           "format": {"type": "json_schema", "schema": anthropic.transform_schema(schema)}},
            timeout=timeout_sec,
        )
        if model in FALLBACK_MODELS:
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        return kwargs

    def _read_default(self, response: Any, model: str, schema: type[T]) -> tuple:
        usage = self._usage_cost(response, model)
        served = getattr(response, "model", None) or model
        stop_reason = getattr(response, "stop_reason", None)
        if stop_reason == "refusal":
            category = getattr(getattr(response, "stop_details", None), "category", None)
            return served, stop_reason, category, None, "refusal", usage
        if stop_reason == "max_tokens":
            return served, stop_reason, None, None, "truncated", usage
        value = self._parse(response, schema)
        return served, stop_reason, None, value, None if value is not None else "invalid_output", usage

    # -------------------------------------------------------- Google provider

    def _google_request(self, model: str, system: str, text: str, images: list[np.ndarray], schema: Any,
                        effort: str, timeout_sec: float, max_tokens: int) -> dict[str, Any]:
        t = genai_types
        parts = [t.Part.from_bytes(data=_jpeg(img), mime_type="image/jpeg") for img in images]
        parts.append(t.Part.from_text(text=text))
        level = GOOGLE_THINKING.get(effort)
        config = t.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=max_tokens,
            response_mime_type="application/json",
            response_json_schema=_google_schema(schema),
            thinking_config=t.ThinkingConfig(thinking_level=level) if level else None,
            # No tools are sent; left on, the library logs a line about it on every call.
            automatic_function_calling=t.AutomaticFunctionCallingConfig(disable=True),
            http_options=t.HttpOptions(timeout=int(timeout_sec * 1000),
                                       retry_options=t.HttpRetryOptions(attempts=self.cfg.max_retries + 1)),
        )
        return dict(model=model, contents=[t.Content(role="user", parts=parts)], config=config)

    @staticmethod
    def _read_google(response: Any, model: str, schema: type[T]) -> tuple:
        served = getattr(response, "model_version", None) or model
        meta = getattr(response, "usage_metadata", None)
        in_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(meta, "candidates_token_count", 0) or 0) + int(
            getattr(meta, "thoughts_token_count", 0) or 0)
        in_price, out_price = price_for(served)
        usage = (in_tok, out_tok, (in_tok * in_price + out_tok * out_price) / 1e6)

        block = _enum_name(getattr(getattr(response, "prompt_feedback", None), "block_reason", None))
        if block:
            return served, block, block.lower(), None, "refusal", usage
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            return served, None, None, None, "invalid_output", usage
        finish = _enum_name(getattr(candidates[0], "finish_reason", None))
        if finish in GOOGLE_REFUSALS:
            return served, finish, finish.lower(), None, "refusal", usage
        if finish == "MAX_TOKENS":
            return served, finish, None, None, "truncated", usage
        parts = getattr(getattr(candidates[0], "content", None), "parts", None) or []
        text = "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False))
        value = _validate(text, schema) if text else None
        return served, finish, None, value, None if value is not None else "invalid_output", usage

    def _fail(self, error: str, model: str) -> VLMResult:
        self.last_error = error
        return VLMResult(None, error, model, None, 0, 0, 0.0, 0.0)

    def _reserve(self, lane: str, amount: float) -> bool:
        budget = self.cfg.budget_usd
        with self._lock:
            committed = sum(self._spent.values()) + sum(self._reserved.values())
            if committed + amount > budget:
                return False
            if lane == "scan":
                scan_cap = (1.0 - self.cfg.verify_budget_share) * budget
                if self._spent["scan"] + self._reserved["scan"] + amount > scan_cap:
                    return False
            self._reserved[lane] += amount
            return True

    def _release(self, lane: str, amount: float) -> None:
        with self._lock:
            self._reserved[lane] = max(0.0, self._reserved[lane] - amount)

    def _settle(self, lane: str, reserved: float, cost: float) -> None:
        with self._lock:
            self._reserved[lane] = max(0.0, self._reserved[lane] - reserved)
            self._spent[lane] += cost

    def _acquire_slot(self, lane: str, wait_sec: float) -> bool:
        bucket = "scan" if lane == "scan" else "priority"
        if bucket == "scan":
            limit = self.cfg.max_calls_per_minute - self.cfg.verify_calls_per_min
        else:
            limit = self.cfg.verify_calls_per_min
        deadline = self._now() + max(0.0, wait_sec)
        while True:
            with self._lock:
                now = self._now()
                window = self._windows[bucket]
                while window and now - window[0] >= RATE_WINDOW_SEC:
                    window.popleft()
                if len(window) < limit:
                    window.append(now)
                    return True
            if self._now() >= deadline:
                return False
            self._sleep(RATE_POLL_SEC)

    @staticmethod
    def _parse(response: Any, schema: type[T]) -> T | None:
        # The last text block is the answer: a server-side fallback can leave partial text before it.
        texts = [b.text for b in getattr(response, "content", None) or [] if getattr(b, "type", None) == "text"]
        if not texts:
            return None
        return _validate(texts[-1], schema)

    @staticmethod
    def _usage_cost(response: Any, requested: str) -> tuple[int, int, float]:
        served = getattr(response, "model", None) or requested
        usage = getattr(response, "usage", None)
        if usage is None:
            return 0, 0, 0.0
        iterations = getattr(usage, "iterations", None)
        parts = iterations if iterations else [usage]
        in_tok = out_tok = 0
        cost = 0.0
        for part in parts:
            i = int(getattr(part, "input_tokens", 0) or 0)
            o = int(getattr(part, "output_tokens", 0) or 0)
            in_price, out_price = price_for(getattr(part, "model", None) or served)
            in_tok += i
            out_tok += o
            cost += (i * in_price + o * out_price) / 1e6
        return in_tok, out_tok, cost

    @staticmethod
    def _classify(exc: Exception) -> str:
        if anthropic is not None:
            if isinstance(exc, anthropic.APITimeoutError):
                return "timeout"
            if isinstance(exc, (anthropic.APIStatusError, anthropic.APIConnectionError)):
                return f"api_error:{type(exc).__name__}"
        if genai_errors is not None and isinstance(exc, genai_errors.APIError):
            log.warning("VLM API error: %s %s", exc.code, exc.status)
            return "api_error:RateLimitError" if exc.code == 429 else f"api_error:{type(exc).__name__}"
        if isinstance(exc, HTTP_TIMEOUTS):
            return "timeout"
        if isinstance(exc, HTTP_ERRORS):
            return f"api_error:{type(exc).__name__}"
        # The type only: an error message or traceback can quote request headers, and so the key.
        log.warning("unexpected VLM call failure: %s", type(exc).__name__)
        return f"error:{type(exc).__name__}"

    def _write_log(self, lane: str, requested: str, r: VLMResult, category: str | None) -> None:
        if self.call_log is None:
            return
        rec = {
            "ts": time.time(),
            "lane": lane,
            "requested_model": requested,
            "served_model": r.model,
            "stop_reason": r.stop_reason,
            "refusal_category": category,
            "input_tokens": r.input_tokens,
            "output_tokens": r.output_tokens,
            "cost_usd": round(r.cost_usd, 6),
            "latency_sec": round(r.latency_sec, 3),
            "error": r.error,
        }
        try:
            with self._log_lock:
                self.call_log.parent.mkdir(parents=True, exist_ok=True)
                with self.call_log.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
        except OSError as exc:
            log.warning("could not write VLM call log: %s", exc)


__all__ = ["FALLBACK_MODELS", "LANES", "Lane", "PRICES", "Provider", "VLMClient", "VLMResult", "price_for",
           "provider_for"]
