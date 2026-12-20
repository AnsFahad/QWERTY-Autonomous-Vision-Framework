"""The only module that calls the VLM API.

Every call is structured-output, budgeted and rate-limited per lane, and never raises: any failure
comes back as a VLMResult with value None and an error code, so callers can degrade to
`unverified_deterministic_fallback`.
"""

from __future__ import annotations

import base64
import json
import logging

import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, Literal, TypeVar, get_args

import cv2
import numpy as np
import pydantic

from qwerty.config import VLMConfig

try:
    import anthropic
except ImportError:  # the client then reports itself unavailable
    anthropic = None  # type: ignore[assignment]

log = logging.getLogger(__name__)

T = TypeVar("T")
Lane = Literal["compile", "classify", "verify", "scan"]
LANES: tuple[str, ...] = get_args(Lane)

# USD per million (input, output) tokens.
PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-5": (5.0, 25.0),
}
FALLBACK_MODELS: frozenset[str] = frozenset({"claude-opus-5-5", "claude-sonnet-5-5"})
FALLBACK_BETA = "server-side-fallback-2026-07-01"

IMAGE_TOKEN_ESTIMATE = 1600
JPEG_QUALITY = 90
RATE_WINDOW_SEC = 60.0
RATE_POLL_SEC = 0.25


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


def _encode_image(img: np.ndarray) -> dict[str, Any]:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        raise ValueError("JPEG encoding failed")
    data = base64.standard_b64encode(buf.tobytes()).decode("ascii")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}


def _has_credentials(client: object) -> bool:
    """Whether the SDK found an API key, a token, or a signed-in profile (environment or disk)."""
    return any(getattr(client, name, None) for name in ("api_key", "auth_token", "credentials",
                                                        "_credential_headers"))


class VLMClient:
    def __init__(self, cfg: VLMConfig, client: object | None = None, call_log: Path | None = None) -> None:
        self.cfg = cfg
        self._client = client
        self.call_log = Path(call_log) if call_log else None
        self.available = not cfg.local_only
        self.last_error: str | None = None
        self._unavailable_reason = "unavailable"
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
        if self.cfg.local_only:
            return self._fail("local_only", model)
        client = self._get_client()
        if client is None:
            return self._fail(self._unavailable_reason, model)

        reserve = self.reservation_usd(system, text, len(images), lane)
        if not self._reserve(lane, reserve):
            return self._fail("budget", model)
        if not self._acquire_slot(lane, wait_sec):
            self._release(lane, reserve)
            return self._fail("rate_limit", model)

        max_tokens = self.cfg.max_tokens_compile if lane == "compile" else self.cfg.max_tokens_verify
        start = time.monotonic()
        try:
            content = [_encode_image(img) for img in images]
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
            with self._lock:
                self._calls[lane] += 1
            # `create`, not `parse`: `parse` validates the text before returning, which loses the stop
            # reason and the usage of a cut-off or refused reply.
            response = client.beta.messages.create(**kwargs)  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - every failure degrades
            self._release(lane, reserve)
            error = self._classify(exc)
            result: VLMResult[T] = VLMResult(None, error, model, None, 0, 0, 0.0, time.monotonic() - start)
            self.last_error = error
            self._write_log(lane, model, result, None)
            return result

        latency = time.monotonic() - start
        in_tok, out_tok, cost = self._usage_cost(response, model)
        self._settle(lane, reserve, cost)
        served = getattr(response, "model", None) or model
        stop_reason = getattr(response, "stop_reason", None)
        category = None
        value: T | None = None
        error: str | None = None
        if stop_reason == "refusal":
            error = "refusal"
            category = getattr(getattr(response, "stop_details", None), "category", None)
        elif stop_reason == "max_tokens":
            error = "truncated"
        else:
            value = self._parse(response, schema)
            if value is None:
                error = "invalid_output"
        if error:
            self.last_error = error
        result = VLMResult(value, error, served, stop_reason, in_tok, out_tok, cost, latency)
        self._write_log(lane, model, result, category)
        return result

    def reservation_usd(self, system: str, text: str, n_images: int, lane: Lane) -> float:
        """Worst-case cost of one call, reserved before it is sent."""
        model = self._model_for(lane)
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

    def _get_client(self) -> object | None:
        if self._client is not None:
            return self._client
        if not self.available:
            return None
        with self._lock:
            if self._client is None:
                try:
                    if anthropic is None:
                        raise ImportError("VLM SDK not installed")
                    client = anthropic.Anthropic(max_retries=self.cfg.max_retries)
                except Exception as exc:  # noqa: BLE001
                    self.available = False
                    self.last_error = self._unavailable_reason = "unavailable"
                    log.warning("VLM client unavailable: %s", type(exc).__name__)
                    return None
                if not _has_credentials(client):
                    # The SDK builds a client without credentials and only fails per request.
                    self.available = False
                    self.last_error = self._unavailable_reason = "unavailable:no_credentials"
                    log.warning("VLM client unavailable: no API key or signed-in profile found")
                    return None
                self._client = client
            return self._client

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
        try:
            return pydantic.TypeAdapter(schema).validate_json(texts[-1])
        except pydantic.ValidationError:
            return None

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
        log.exception("unexpected VLM call failure")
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


__all__ = ["FALLBACK_MODELS", "LANES", "Lane", "PRICES", "VLMClient", "VLMResult", "price_for"]
