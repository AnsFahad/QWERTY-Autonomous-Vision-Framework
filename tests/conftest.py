"""Shared test fakes. The default suite needs no network and no API key."""

from __future__ import annotations

import threading
import time
from collections import deque
from types import SimpleNamespace
from typing import Any

import pytest

from qwerty.vlm_client import LANES, VLMResult


class FakeVLM:
    """Stands in for VLMClient. Queue replies with .queue(), or set a default with .always()."""

    def __init__(self) -> None:
        self.available = True
        self.last_error: str | None = None
        self.delay = 0.0
        self.requests: list[SimpleNamespace] = []
        self._queue: deque[Any] = deque()
        self._always: VLMResult | None = None
        self._lock = threading.Lock()
        self._calls = {lane: 0 for lane in LANES}

    def queue(self, item: Any) -> None:
        with self._lock:
            self._queue.append(item)

    def always(self, value: Any, error: str | None = None) -> None:
        self._always = _result(value, error)

    def ask(self, system, text, images, schema, effort, timeout_sec, lane, wait_sec=0.0) -> VLMResult:
        with self._lock:
            self.requests.append(SimpleNamespace(system=system, text=text, images=len(images), schema=schema,
                                      effort=effort, lane=lane))
            self._calls[lane] += 1
            item = self._queue.popleft() if self._queue else self._always
        if self.delay:
            time.sleep(self.delay)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, VLMResult):
            return item
        if item is None:
            return _result(None, "unavailable")
        return _result(item, None)

    def stats(self) -> dict:
        with self._lock:
            lanes = {lane: {"calls": n, "spent_usd": 0.0} for lane, n in self._calls.items()}
            return {"lanes": lanes, "calls": sum(self._calls.values()), "spent_usd": 0.0}


def _result(value: Any, error: str | None) -> VLMResult:
    return VLMResult(value=value if error is None else None, error=error, model="fake", stop_reason=None,
                     input_tokens=0, output_tokens=0, cost_usd=0.0, latency_sec=0.0)


@pytest.fixture
def fake_vlm() -> FakeVLM:
    return FakeVLM()
