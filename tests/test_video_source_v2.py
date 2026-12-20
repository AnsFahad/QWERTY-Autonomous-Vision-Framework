"""VideoSource: exact frame timestamps for files, stride, and the live grabber."""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np
import pytest

from qwerty.video_source import TimedFrame, VideoOpenError, VideoSource


def make_clip(tmp_path, fps=25, n=30, size=(64, 48)):
    path = tmp_path / "clip.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for k in range(n):
        img = np.full((size[1], size[0], 3), (k * 8) % 255, np.uint8)
        w.write(img)
    w.release()
    return path


class FakeCap:
    """Minimal cv2.VideoCapture stand-in. pos_ms(idx) gives POS_MSEC after frame idx was read or grabbed."""

    def __init__(self, n=30, fps=30.0, pos_ms=None, prop_size=(64, 48), frame_size=(64, 48), opened=True,
                 read_delay=0.0):
        self.n, self.fps, self.opened, self.read_delay = n, fps, opened, read_delay
        self.pos_ms = pos_ms or (lambda i: i * 1000.0 / fps)
        self.prop_size, self.frame_size = prop_size, frame_size
        self.idx = -1
        self.decoded = 0

    def isOpened(self):
        return self.opened

    def _advance(self):
        if self.read_delay:
            time.sleep(self.read_delay)
        if self.idx + 1 >= self.n:
            return False
        self.idx += 1
        return True

    def read(self):
        if not self._advance():
            return False, None
        self.decoded += 1
        w, h = self.frame_size
        return True, np.full((h, w, 3), self.idx % 255, np.uint8)

    def grab(self):
        return self._advance()

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        if prop == cv2.CAP_PROP_POS_MSEC:
            return self.pos_ms(self.idx) if self.idx >= 0 else 0.0
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return float(self.n)
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self.prop_size[0])
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self.prop_size[1])
        return 0.0

    def release(self):
        self.opened = False


@pytest.mark.parametrize("api", [cv2.CAP_FFMPEG, cv2.CAP_MSMF])
def test_pos_msec_is_frame_start(tmp_path, api):
    clip = make_clip(tmp_path, fps=25, n=30)
    if not cv2.VideoCapture(str(clip), api).isOpened():
        pytest.skip(f"backend {api} cannot open the test clip on this machine")
    src = VideoSource(str(clip), process_fps=None, capture_factory=lambda s: cv2.VideoCapture(s, api))
    assert [round(f.t_sec, 3) for f in src] == [round(k / 25, 3) for k in range(30)]


def test_frames_are_timed_frames_with_index(tmp_path):
    src = VideoSource(str(make_clip(tmp_path, fps=25, n=10)), process_fps=None)
    frames = list(src)
    assert all(isinstance(f, TimedFrame) for f in frames)
    assert [f.frame_idx for f in frames] == list(range(10))
    assert frames[0].wall_clock is None and frames[0].orig_size is None and not src.is_live
    assert src.total_frames == 10 and src.stride == 1


def test_timestamps_without_fps_metadata():
    src = VideoSource("x.mp4", process_fps=None, capture_factory=lambda s: FakeCap(fps=0.0, pos_ms=lambda i: 0.0))
    ts = [f.t_sec for f in src]
    assert src.src_fps == 30.0
    assert ts[3] == pytest.approx(0.1, abs=1e-6)


@pytest.mark.parametrize("meta_fps", [0.0, 1000.0, 90000.0])  # missing, or a timebase reported as the rate
def test_rate_is_measured_when_metadata_is_missing_or_implausible(meta_fps):
    src = VideoSource("x.mp4", process_fps=30.0,
                      capture_factory=lambda s: FakeCap(n=120, fps=meta_fps, pos_ms=lambda i: i * 1000.0 / 60))
    assert src.src_fps == pytest.approx(60.0) and src.stride == 2
    frames = list(src)
    assert [f.frame_idx for f in frames] == list(range(0, 120, 2))  # the probe frame is not lost or repeated
    assert frames[1].t_sec == pytest.approx(2 / 60) and frames[-1].t_sec == pytest.approx(118 / 60)


def test_non_increasing_pos_falls_back_to_index():
    src = VideoSource("x.mp4", process_fps=None,
                      capture_factory=lambda s: FakeCap(fps=25.0, pos_ms=lambda i: 40.0 * min(i, 4)))
    ts = [f.t_sec for f in src]
    assert ts[4] == pytest.approx(4 / 25) and ts[6] == pytest.approx(6 / 25)
    assert all(b > a for a, b in zip(ts, ts[1:]))


def test_start_offset_removed():
    src = VideoSource("x.mp4", process_fps=None,
                      capture_factory=lambda s: FakeCap(fps=25.0, pos_ms=lambda i: 40.0 + i * 40.0))
    ts = [f.t_sec for f in src]
    assert ts[0] == 0.0 and ts[5] == pytest.approx(0.2)


def test_small_start_value_kept():
    src = VideoSource("x.mp4", process_fps=None,
                      capture_factory=lambda s: FakeCap(fps=25.0, pos_ms=lambda i: 10.0 + i * 40.0))
    assert [f.t_sec for f in src][1] == pytest.approx(0.05)


def test_stride_keeps_exact_times():
    caps = []

    def factory(s):
        caps.append(FakeCap(n=20, fps=59.94))
        return caps[-1]

    src = VideoSource("x.mp4", process_fps=30.0, capture_factory=factory)
    frames = list(src)
    assert src.stride == 2 and src.process_fps == pytest.approx(29.97)
    assert [f.frame_idx for f in frames] == list(range(0, 20, 2))
    assert frames[1].t_sec == pytest.approx(2 / 59.94, abs=1e-4)
    assert caps[-1].decoded == 10  # skipped frames are grabbed, not decoded


def test_unreadable_video_raises(tmp_path):
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    with pytest.raises(VideoOpenError):
        VideoSource(str(empty))


def test_first_read_failure_raises():
    with pytest.raises(VideoOpenError):
        VideoSource("x.mp4", capture_factory=lambda s: FakeCap(n=0))


def test_size_from_first_frame():
    src = VideoSource("x.mp4", capture_factory=lambda s: FakeCap(prop_size=(1920, 1080), frame_size=(1080, 1920)))
    assert (src.width, src.height) == (1080, 1920)


def test_live_detection():
    assert VideoSource("rtsp://cam", capture_factory=lambda s: FakeCap(n=2)).is_live
    assert VideoSource(0, capture_factory=lambda s: FakeCap(n=2)).is_live


class UnknownLengthCap(FakeCap):
    def get(self, prop):
        return -1.0 if prop == cv2.CAP_PROP_FRAME_COUNT else super().get(prop)


def test_web_link_to_a_file_is_read_as_a_file():
    src = VideoSource("https://host/clip.mp4", process_fps=None, capture_factory=lambda s: FakeCap(n=90, fps=30.0))
    assert not src.is_live and src.total_frames == 90
    frames = list(src)
    assert len(frames) == 90 and frames[45].t_sec == pytest.approx(1.5)  # media time, nothing dropped


def test_web_link_without_a_known_length_is_live():
    for url in ("http://cam/live.m3u8", "https://cam/stream"):
        src = VideoSource(url, capture_factory=lambda s: UnknownLengthCap(n=2))
        assert src.is_live and src.total_frames is None
        src.close()
    assert VideoSource("rtsp://cam", capture_factory=lambda s: FakeCap(n=2)).is_live  # length is ignored for RTSP


def test_live_source_reconnects():
    opened = []

    def flaky_cap(s):
        opened.append(s)
        if len(opened) <= 2:
            return FakeCap(n=5, read_delay=0.02)
        return FakeCap(opened=False)

    src = VideoSource("rtsp://cam", capture_factory=flaky_cap, reconnect_backoff_sec=0)
    frames = list(src)
    assert len(frames) == 10 and all(b.t_sec >= a.t_sec for a, b in zip(frames, frames[1:]))
    assert frames[0].wall_clock is not None and src.drops == 0
    assert len(opened) == 2 + src.reconnect_attempts


def test_live_source_gives_up_when_reopened_streams_deliver_nothing():
    opened = []

    def hung_encoder(s):
        opened.append(s)
        return FakeCap(n=3 if len(opened) == 1 else 0)  # handshake works, no frames after the first open

    src = VideoSource("rtsp://cam", capture_factory=hung_encoder, reconnect_backoff_sec=0)
    done = threading.Event()
    frames = []

    def consume():
        frames.extend(src)
        done.set()

    threading.Thread(target=consume, daemon=True).start()
    try:
        assert done.wait(5.0), "the run never ended"
        assert frames and len(opened) == 1 + src.reconnect_attempts
    finally:
        src.close()


def test_live_timestamps_start_when_iteration_starts():
    src = VideoSource("rtsp://cam", capture_factory=lambda s: FakeCap(n=50, read_delay=0.01))
    try:
        time.sleep(0.5)  # models loading between open and the first frame
        first = next(iter(src))
        assert first.t_sec < 0.2
    finally:
        src.close()


def test_live_grabber_drops_backlog():
    produced = []
    lock = threading.Lock()

    class Producer(FakeCap):
        def read(self):
            ok, frame = super().read()
            if ok:
                with lock:
                    produced.append(self.idx)
            return ok, frame

    src = VideoSource(0, capture_factory=lambda s: Producer(n=60, fps=60.0, read_delay=1 / 60),
                      reconnect_attempts=0)
    got = []
    for f in src:
        with lock:
            newest = produced[-1]
        got.append((f.frame_idx, newest))
        time.sleep(0.1)
    assert src.drops > 0
    assert all(0 <= newest - idx <= 1 for idx, newest in got)  # newest frame, not a backlog
    assert [i for i, _ in got] == sorted({i for i, _ in got})
    src.close()


def test_close_stops_live_grabber():
    src = VideoSource(0, capture_factory=lambda s: FakeCap(n=10_000, read_delay=0.005))
    it = iter(src)
    next(it)
    src.close()
    assert src._thread is None or not src._thread.is_alive()


def test_stream_credentials_are_masked_in_errors_and_logs(caplog):
    url = "rtsp://admin:s3cr@t-pw@camera.example/stream"
    with pytest.raises(VideoOpenError) as err:
        VideoSource(url, capture_factory=lambda s: FakeCap(opened=False))
    assert "s3cr" not in str(err.value) and "camera.example/stream" in str(err.value)

    opened = []
    src = VideoSource(url, reconnect_backoff_sec=0,
                      capture_factory=lambda s: opened.append(s) or FakeCap(n=2, opened=len(opened) == 1))
    list(src)
    assert "reconnecting to rtsp://***@camera.example/stream" in caplog.text and "s3cr" not in caplog.text
    assert opened[0] == url  # the capture itself still gets the credentials


def test_close_never_releases_a_capture_that_is_still_reading(monkeypatch):
    """Releasing a native capture while another thread is inside read() can crash the process."""
    import qwerty.video_source as vs

    monkeypatch.setattr(vs, "CLOSE_JOIN_SEC", 0.1)
    unblock, reading = threading.Event(), threading.Event()
    events = []

    class Stuck(FakeCap):
        def read(self):
            if self.idx >= 0:  # every read after the first blocks, like a stalled network stream
                reading.set()
                unblock.wait(5.0)
                events.append("read returned")
                return False, None
            return super().read()

        def release(self):
            events.append("release")
            super().release()

    src = VideoSource("rtsp://cam", capture_factory=lambda s: Stuck(n=50), reconnect_attempts=0)
    it = iter(src)
    next(it)
    assert reading.wait(2.0)
    src.close()
    assert events == []  # the reader is still inside read(): close() leaves the capture alone
    unblock.set()
    assert wait_until(lambda: events == ["read returned", "release"])


def wait_until(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return cond()
