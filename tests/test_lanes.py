"""Scan and verify lane queues: bounded, thread-safe, never blocking."""

import threading

import pytest

from qwerty.lanes import DropOldestQueue, VerifyQueue


def test_drop_oldest_at_four():
    q = DropOldestQueue(4)
    dropped = [q.put(i) for i in range(10)]
    assert q.dropped == 6 and len(q) == 4
    assert dropped == [None] * 4 + [0, 1, 2, 3, 4, 5]
    assert [q.get_nowait() for _ in range(5)] == [6, 7, 8, 9, None]


def test_verify_queue_overflow():
    q = VerifyQueue(64)
    results = [q.put(i) for i in range(70)]
    assert results.count(False) == 6 and results[-6:] == [False] * 6
    assert q.overflow == 6 and len(q) == 64
    assert q.get_nowait() == 0  # FIFO: nothing already accepted is dropped


def test_drain_all_empties():
    q = VerifyQueue(8)
    for i in range(5):
        q.put(i)
    assert q.drain_all() == [0, 1, 2, 3, 4]
    assert len(q) == 0 and q.get_nowait() is None and q.drain_all() == []


def test_bad_maxsize_rejected():
    with pytest.raises(ValueError):
        DropOldestQueue(0)
    with pytest.raises(ValueError):
        VerifyQueue(0)


def test_concurrent_puts_and_gets_lose_nothing():
    q = VerifyQueue(10_000)
    got = []

    def producer(base):
        for i in range(1000):
            q.put(base + i)

    threads = [threading.Thread(target=producer, args=(k * 1000,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    while (item := q.get_nowait()) is not None:
        got.append(item)
    assert sorted(got) == list(range(4000))

    d = DropOldestQueue(4)
    threads = [threading.Thread(target=lambda: [d.put(i) for i in range(500)]) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(d) == 4 and d.dropped == 2000 - 4
