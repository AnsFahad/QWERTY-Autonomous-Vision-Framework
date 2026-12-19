"""StageTimer percentiles."""

import pytest

from qwerty.timing import StageTimer


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_stage_timer_percentiles():
    clock = Clock()
    timer = StageTimer(clock=clock)
    for ms in range(1, 101):  # 1..100 ms
        with timer.stage("rules"):
            clock.t += ms / 1000
    with timer.stage("read"):
        clock.t += 0.005
    s = timer.summary()
    assert s["rules"]["p50"] == pytest.approx(50.5) and s["rules"]["p95"] == pytest.approx(95.05)
    assert s["rules"]["n"] == 100 and s["read"]["p50"] == pytest.approx(5.0)


def test_stage_records_on_exception():
    clock = Clock()
    timer = StageTimer(clock=clock)
    with pytest.raises(ValueError):
        with timer.stage("x"):
            clock.t += 0.002
            raise ValueError
    assert timer.summary()["x"]["p50"] == pytest.approx(2.0)


def test_memory_bounded():
    timer = StageTimer(max_samples=100)
    for _ in range(1000):
        with timer.stage("a"):
            pass
    assert timer.summary()["a"]["n"] == 100


def test_empty_summary():
    assert StageTimer().summary() == {}
