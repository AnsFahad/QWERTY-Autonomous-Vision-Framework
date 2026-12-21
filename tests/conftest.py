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
                                      effort=effort, lane=lane, wait_sec=wait_sec))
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


@pytest.fixture(autouse=True)
def _no_installed_crash_model(monkeypatch, tmp_path_factory):
    """Tests never pick up crash model weights installed on this machine; they inject a model when needed."""
    monkeypatch.setenv("QWERTY_CRASH_WEIGHTS", str(tmp_path_factory.getbasetemp() / "no_crash_model.safetensors"))


@pytest.fixture
def fake_vlm() -> FakeVLM:
    return FakeVLM()


SNAPSHOT_DEFAULTS = {
    "status": 1, "score": 0.9, "pos_3d": (0.0, 0.0, 10.0), "velocity_3d": (0.0, 0.0, 0.0),
    "acceleration_3d": (0.0, 0.0, 0.0), "age": 10, "hits": 10, "time_since_update": 0,
    "stability_score": 0.9, "history": [], "depth": 10.0, "class_id": 0,
}


class FakePerception:
    """Replays scripted track lists, one per step, in the Perception snapshot shape."""

    def __init__(self, scripted: list[list[dict]], classes: list[str] | None = None, box_history_sec: float = 3.0):
        self.scripted = scripted
        self.classes = classes
        self.box_history_sec = box_history_sec
        self.configured: tuple | None = None
        self._i = 0
        self._boxes: dict[int, list] = {}

    def configure(self, width: int, height: int, fps: float) -> None:
        self.configured = (width, height, fps)

    def reset(self) -> None:
        self._i = 0
        self._boxes.clear()

    def step(self, tf) -> list[dict]:
        tracks = self.scripted[self._i] if self._i < len(self.scripted) else []
        self._i += 1
        out = []
        for raw in tracks:
            snap = {**SNAPSHOT_DEFAULTS, **raw}
            if "class_name" not in raw:
                snap["class_name"] = self.classes[snap["class_id"]] if self.classes else "object"
            hist = self._boxes.setdefault(snap["id"], [])
            if snap["time_since_update"] == 0:
                hist.append((tf.t_sec, list(snap["bbox"])))
            while hist and hist[0][0] < tf.t_sec - self.box_history_sec:
                hist.pop(0)
            snap["box_history"] = list(hist)
            out.append(snap)
        return out


@pytest.fixture
def fake_perception_cls():
    return FakePerception
