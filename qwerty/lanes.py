"""Bounded, thread-safe, non-blocking queues for the VLM worker lanes.

The scan lane keeps only the newest items (old montages lose value fast);
the verify lane never drops an accepted item and tells the caller when it
is full, so the candidate can be reported unverified instead of lost.
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Generic, TypeVar

__all__ = ["DropOldestQueue", "VerifyQueue"]

T = TypeVar("T")


class _Bounded(Generic[T]):
    def __init__(self, maxsize: int):
        if int(maxsize) < 1:
            raise ValueError(f"maxsize must be >= 1, got {maxsize}")
        self.maxsize = int(maxsize)
        self._items: deque[T] = deque()
        self._lock = threading.Lock()

    def get_nowait(self) -> T | None:
        with self._lock:
            return self._items.popleft() if self._items else None

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


class DropOldestQueue(_Bounded[T]):
    def __init__(self, maxsize: int):
        super().__init__(maxsize)
        self.dropped = 0

    def put(self, item: T) -> T | None:
        """Add `item`; when full, evict and return the oldest item."""
        with self._lock:
            old = None
            if len(self._items) >= self.maxsize:
                old = self._items.popleft()
                self.dropped += 1
            self._items.append(item)
            return old


class VerifyQueue(_Bounded[T]):
    def __init__(self, maxsize: int):
        super().__init__(maxsize)
        self.overflow = 0

    def put(self, item: T) -> bool:
        """Add `item`; returns False (and counts an overflow) when the queue is full."""
        with self._lock:
            if len(self._items) >= self.maxsize:
                self.overflow += 1
                return False
            self._items.append(item)
            return True

    def drain_all(self) -> list[T]:
        with self._lock:
            items = list(self._items)
            self._items.clear()
            return items
