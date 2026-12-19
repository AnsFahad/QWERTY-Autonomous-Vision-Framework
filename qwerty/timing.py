"""Per-stage wall-clock timing with bounded memory."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from contextlib import contextmanager
from typing import Callable, Iterator

import numpy as np

__all__ = ["StageTimer"]


class StageTimer:
    def __init__(self, max_samples: int = 10_000, clock: Callable[[], float] = time.perf_counter):
        self._clock = clock
        self._ms: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=max_samples))

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        t0 = self._clock()
        try:
            yield
        finally:
            self._ms[name].append((self._clock() - t0) * 1000.0)

    def summary(self) -> dict[str, dict[str, float]]:
        out = {}
        for name, samples in self._ms.items():
            if samples:
                a = np.fromiter(samples, dtype=float)
                out[name] = {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "n": len(a)}
        return out
