"""Mode C semantic worker: lanes, dispatcher thread, results only through poll_results."""

import math
import threading
import time
from concurrent.futures import Executor, Future

import numpy as np
import pytest

import qwerty.semantic_worker as sw
from qwerty.config import SearchConfig
from qwerty.fast_path import Candidate
from qwerty.schemas import DetectionPlan, ModelVerdict
from qwerty.semantic_worker import SemanticWorker
from qwerty.video_source import TimedFrame

FPS = 30.0


class SyncExecutor(Executor):
    """Runs each job inline on the submitting (dispatcher) thread."""

    def __init__(self, n=1):
        self.n = n
        self.shut = False

    def submit(self, fn, *args, **kwargs):
        f = Future()
        try:
            f.set_result(fn(*args, **kwargs))
        except BaseException as e:  # pragma: no cover - jobs catch their own errors
            f.set_exception(e)
        return f

    def shutdown(self, wait=True, *, cancel_futures=False):
        self.shut = True


def plan(scan=True):
    return DetectionPlan(prompt="p", yolo_classes=["person"], fast_rules=[], needs_semantic_scan=scan,
                         vlm_rubric="fights", event_labels=["fight"], source="keyword_fallback")


def frame(i, size=(480, 640), value=None):
    img = np.full((*size, 3), (i * 7) % 256 if value is None else value, np.uint8)
    return TimedFrame(img, i / FPS, i)


def candidate(i=0):
    strip = [frame(i), frame(i + 15), frame(i + 30)]
    return Candidate(candidate_id=100 + i, mode="fast_rule", anomaly_type="collision", track_ids=(1, 2),
                     episode_key=("fast_rule", 0, (1, 2)), t_sec=strip[1].t_sec, start_sec=strip[1].t_sec,
                     frame_idx=strip[1].frame_idx, bbox=[300, 220, 340, 260], detail="ttc", strip=strip)


def verdict(ok=True):
    return ModelVerdict(is_anomaly=ok, anomaly_type="collision", severity="high", confidence=0.9, reasoning="r",
                        evidence_tile=2, first_tile=1, last_tile=4)


def make_worker(vlm, scan=True, executor_factory=SyncExecutor, recorded=False, **sem):
    cfg = SearchConfig()
    for k, v in sem.items():
        setattr(cfg.semantic, k, v)
    return SemanticWorker(cfg, plan(scan), vlm, executor_factory=executor_factory, recorded=recorded)


def feed(w, n, start=0, size=(480, 640)):
    for i in range(start, start + n):
        w.observe(frame(i, size), [])


def wait_for(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_observe_never_blocks_on_slow_vlm(fake_vlm):
    fake_vlm.delay = 2.0
    fake_vlm.always(verdict())
    from concurrent.futures import ThreadPoolExecutor
    w = make_worker(fake_vlm, executor_factory=ThreadPoolExecutor, heartbeat_sec=0.0, sample_interval_sec=0.1)
    w.start()
    try:
        t0 = time.perf_counter()
        feed(w, 120)
        for i in range(5):
            w.submit_candidate(candidate(i))
        assert time.perf_counter() - t0 < 0.5
    finally:
        w.stop()


def test_verified_candidate_result(fake_vlm):
    fake_vlm.always(verdict())
    w = make_worker(fake_vlm, scan=False)
    w.start()
    w.submit_candidate(candidate())
    w.drain(5.0)
    res = w.poll_results()
    assert len(res) == 1 and res[0].verdict.verification_status == "vlm_verified" and not res[0].rejected
    req = fake_vlm.requests[0]
    assert req.lane == "verify" and req.images == 1 and req.schema is ModelVerdict
    assert w.stats()["verifications"] == 1
    w.stop()


def test_job_exception_becomes_unverified(fake_vlm, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("montage failed")
    monkeypatch.setattr(sw, "build_verify_job", boom)
    w = make_worker(fake_vlm, scan=False)
    w.start()
    w.submit_candidate(candidate())
    w.drain(5.0)
    res = w.poll_results()
    assert len(res) == 1 and res[0].error == "error:RuntimeError"
    assert res[0].verdict.verification_status == "unverified_deterministic_fallback"
    assert fake_vlm.requests == []
    w.stop()


def test_vlm_exception_becomes_unverified(fake_vlm):
    fake_vlm.queue(ValueError("sdk blew up"))
    w = make_worker(fake_vlm, scan=False)
    w.start()
    w.submit_candidate(candidate())
    w.drain(5.0)
    res = w.poll_results()
    assert len(res) == 1 and res[0].error == "error:ValueError"
    w.stop()


def test_drain_timeout_emits_remaining_unverified(fake_vlm):
    from concurrent.futures import ThreadPoolExecutor
    fake_vlm.delay = 1.0
    fake_vlm.always(verdict())
    w = make_worker(fake_vlm, scan=False, executor_factory=ThreadPoolExecutor)
    for i in range(10):
        w.submit_candidate(candidate(i))
    w.start()
    t0 = time.perf_counter()
    w.drain(0.1)
    assert time.perf_counter() - t0 < 0.6
    res = w.poll_results()
    assert len(res) == 10 and all(r.error == "drain_timeout" for r in res)
    assert sorted(r.candidate.candidate_id for r in res) == list(range(100, 110))
    assert w.stats()["drain_unverified"] == 10
    time.sleep(1.2)  # in-flight calls finish after the drain: their results are discarded
    assert w.poll_results() == []
    w.stop()


def test_results_only_via_poll(fake_vlm):
    fake_vlm.always(verdict())
    w = make_worker(fake_vlm, scan=False)
    w.start()
    w.submit_candidate(candidate())
    assert wait_for(lambda: w._results.qsize() == 1)
    first = w.poll_results()
    assert len(first) == 1 and w.poll_results() == []
    w.stop()


def test_verify_served_before_scan(fake_vlm):
    fake_vlm.always(verdict())
    w = make_worker(fake_vlm, heartbeat_sec=0.0)
    feed(w, 3)  # a heartbeat scan is due at t=0
    w.submit_candidate(candidate())
    w.start()
    w.drain(5.0)
    assert [r.lane for r in fake_vlm.requests][:2] == ["verify", "scan"]
    scan_req = fake_vlm.requests[1]
    assert scan_req.images == 1 and scan_req.schema is ModelVerdict
    w.stop()


def test_scan_results_need_anomaly(fake_vlm):
    fake_vlm.always(ModelVerdict(is_anomaly=True, anomaly_type="fight", severity="high", confidence=0.8,
                                 reasoning="r", evidence_tile=1, first_tile=1, last_tile=1))
    w = make_worker(fake_vlm, heartbeat_sec=0.0)
    w.start()
    feed(w, 3)
    w.drain(5.0)
    res = w.poll_results()
    assert len(res) == 1 and res[0].candidate.mode == "semantic_action" and res[0].candidate.anomaly_type == "fight"
    assert w.stats()["scans"] == 1
    w.stop()


def test_ring_memory_bounded(fake_vlm):
    w = make_worker(fake_vlm, scan=False)
    cfg = w.cfg.semantic
    for i in range(60 * 60):
        w.observe(TimedFrame(np.zeros((1080, 1920, 3), np.uint8), i / 60.0, i), [])
    assert len(w._ring) <= math.ceil((cfg.window_sec + 1) * cfg.ring_fps)
    assert all(max(f.frame.shape[:2]) == cfg.ring_long_side and f.orig_size == (1920, 1080) for f in w._ring)
    assert set(w._ring_tracks) <= {f.frame_idx for f in w._ring}


def test_ring_holds_copies(fake_vlm):
    w = make_worker(fake_vlm, scan=False)
    f = frame(0)
    w.observe(f, [])
    assert not np.shares_memory(w._ring[0].frame, f.frame)


def test_semantic_scan_disabled_when_plan_says_no(fake_vlm):
    fake_vlm.always(verdict())
    w = make_worker(fake_vlm, scan=False, heartbeat_sec=0.0, sample_interval_sec=0.1)
    w.start()
    feed(w, 300)
    w.drain(5.0)
    assert fake_vlm.requests == [] and w.stats()["scans"] == 0
    w.stop()


def test_scan_lane_drops_oldest(fake_vlm):
    w = make_worker(fake_vlm, heartbeat_sec=0.0, sample_interval_sec=0.1)
    feed(w, 300)  # not started: scans pile up in a lane of 4
    assert w.stats()["dropped_scans"] > 0 and len(w._scan_q) == 4


def test_a_recorded_file_keeps_every_scan(fake_vlm):
    w = make_worker(fake_vlm, recorded=True, heartbeat_sec=0.0, sample_interval_sec=0.1)
    feed(w, 300)  # not started: every scan waits its turn
    assert w.stats()["dropped_scans"] == 0 and len(w._scan_q) > w.cfg.semantic.scan_queue_size


def test_a_recorded_file_still_has_a_queue_limit(fake_vlm):
    w = make_worker(fake_vlm, recorded=True, heartbeat_sec=0.0, sample_interval_sec=0.1, file_scan_queue_size=5)
    feed(w, 300)
    assert len(w._scan_q) == 5 and w.stats()["dropped_scans"] > 0


def _scan_waits(vlm, recorded):
    vlm.always(verdict(False))
    w = make_worker(vlm, recorded=recorded, heartbeat_sec=0.0)
    w.start()
    feed(w, 3)
    w.drain(5.0)
    w.stop()
    return w, {r.wait_sec for r in vlm.requests if r.lane == "scan"}


def test_a_recorded_file_scan_waits_for_a_call_slot(fake_vlm):
    w, waits = _scan_waits(fake_vlm, recorded=True)
    assert waits == {w.cfg.semantic.file_scan_wait_sec} and w.cfg.semantic.file_scan_wait_sec > 0


def test_a_live_scan_never_waits_for_a_call_slot(fake_vlm):
    _, waits = _scan_waits(fake_vlm, recorded=False)
    assert waits == {0.0}


def test_a_queued_scan_keeps_only_the_frames_it_sends(fake_vlm):
    from qwerty.semantic_jobs import build_scan_job
    w = make_worker(fake_vlm, heartbeat_sec=0.0, sample_interval_sec=0.1)
    tracks = [{"id": 1, "class_name": "person", "bbox": [1.0, 2.0, 30.0, 40.0], "time_since_update": 0}]
    full_ring = full_tracks = None
    for i in range(int(FPS * 5)):  # the ring fills after window_sec + 1 s, so trimming matters by the end
        queued = len(w._scan_q) + w._scan_q.dropped
        w.observe(frame(i), tracks)
        if len(w._scan_q) + w._scan_q.dropped > queued:
            full_ring, full_tracks = list(w._ring), dict(w._ring_tracks)
    assert len(full_ring) > 4
    while len(w._scan_q) > 1:
        w._scan_q.get_nowait()
    spec = w._scan_q.get_nowait()  # the newest scan, queued with full_ring in the ring
    assert 1 <= len(spec.ring) <= 4 and set(spec.tracks) == {f.frame_idx for f in spec.ring}
    sent = build_scan_job(spec.ring, spec.tracks, w.plan, w.cfg.semantic.window_sec)
    whole = build_scan_job(full_ring, full_tracks, w.plan, w.cfg.semantic.window_sec)
    assert [f.frame_idx for f in sent.tiles] == [f.frame_idx for f in whole.tiles]
    assert np.array_equal(sent.image, whole.image) and sent.text == whole.text


def test_a_recorded_file_waits_longer_at_the_end_for_queued_scans(fake_vlm):
    w = make_worker(fake_vlm, recorded=True, heartbeat_sec=0.0, sample_interval_sec=0.1,
                    drain_timeout_sec=10.0, file_drain_sec_per_scan=2.0)
    feed(w, 30)
    n = len(w._scan_q)
    assert n > 1 and w.drain_budget() == pytest.approx(10.0 + 2.0 * n)


def test_a_live_source_keeps_the_fixed_end_wait(fake_vlm):
    w = make_worker(fake_vlm, heartbeat_sec=0.0, sample_interval_sec=0.1, drain_timeout_sec=10.0)
    feed(w, 30)
    assert w.drain_budget() == 10.0


def test_verify_overflow_is_unverified_immediately(fake_vlm):
    w = make_worker(fake_vlm, scan=False, verify_queue_size=2)
    for i in range(5):
        w.submit_candidate(candidate(i))
    res = w.poll_results()
    assert len(res) == 3 and all(r.error == "verify_queue_full" for r in res)
    assert all(r.verdict.verification_status == "unverified_deterministic_fallback" for r in res)
    assert w.stats()["overflow_unverified"] == 3


def test_no_vlm_degrades(fake_vlm):
    w = SemanticWorker(SearchConfig(), plan(False), None, executor_factory=SyncExecutor)
    w.start()
    w.submit_candidate(candidate())
    w.drain(5.0)
    res = w.poll_results()
    assert len(res) == 1 and res[0].error == "unavailable"
    w.stop()


def test_stop_shuts_executor_down(fake_vlm):
    made = []

    def factory(n):
        made.append(SyncExecutor(n))
        return made[-1]

    w = make_worker(fake_vlm, executor_factory=factory, max_concurrent_calls=3)
    w.start()
    w.stop()
    assert made[0].n == 3 and made[0].shut
    assert not any(t.name == "qwerty-semantic-dispatch" and t.is_alive() for t in threading.enumerate())


def test_scans_use_the_scan_effort_and_verification_its_own(fake_vlm):
    fake_vlm.always(verdict())
    cfg = SearchConfig()
    cfg.semantic.heartbeat_sec = 0.0
    cfg.vlm.verifier_effort = "high"  # the max preset raises verification only
    w = SemanticWorker(cfg, plan(True), fake_vlm, executor_factory=SyncExecutor)
    w.start()
    feed(w, 3)
    w.submit_candidate(candidate())
    w.drain(5.0)
    w.stop()
    efforts = {r.lane: r.effort for r in fake_vlm.requests}
    assert efforts == {"scan": "low", "verify": "high"}


def _scanned(vlm, **sem):
    w = make_worker(vlm, heartbeat_sec=0.0, sample_interval_sec=0.1, **sem)
    w.start()
    feed(w, 30)
    w.drain(5.0)
    w.stop()
    return w.stats()


def test_unanswered_scans_are_counted(fake_vlm):
    fake_vlm.always(None, error="timeout")
    s = _scanned(fake_vlm)
    assert s["scans"] > 0 and s["failed_scans"] == s["scans"]


def test_answered_scans_are_not_counted_as_failed(fake_vlm):
    fake_vlm.always(verdict(False))
    s = _scanned(fake_vlm)
    assert s["scans"] > 0 and s["failed_scans"] == 0


def test_local_only_scans_are_not_failures(fake_vlm):
    """The user asked for no VLM; that is not a failed call."""
    fake_vlm.always(None, error="local_only")
    s = _scanned(fake_vlm)
    assert s["scans"] > 0 and s["failed_scans"] == 0


def test_scans_cut_off_by_the_drain_are_counted_as_failed(fake_vlm):
    from concurrent.futures import ThreadPoolExecutor
    fake_vlm.delay = 1.0
    fake_vlm.always(verdict(False))
    w = make_worker(fake_vlm, executor_factory=ThreadPoolExecutor, heartbeat_sec=0.0, sample_interval_sec=0.1)
    feed(w, 30)  # fills the scan lane before the dispatcher starts
    queued = len(w._scan_q)
    assert queued > 1
    w.start()
    w.drain(0.1)
    w.stop()
    s = w.stats()
    assert s["scans"] == queued and s["failed_scans"] == queued


def test_a_scan_the_executor_refuses_is_counted(fake_vlm):
    class Refusing(SyncExecutor):
        def submit(self, fn, *args, **kwargs):
            raise RuntimeError("can't start new thread")

    w = make_worker(fake_vlm, executor_factory=Refusing, heartbeat_sec=0.0, sample_interval_sec=0.1)
    feed(w, 30)
    w.start()
    assert wait_for(lambda: w.stats()["failed_scans"] > 0)
    w.stop()
    assert w.stats()["scans"] == w.stats()["failed_scans"]
