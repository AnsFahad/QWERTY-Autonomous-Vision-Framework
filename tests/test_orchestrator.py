"""run_search end to end with fakes; slow tests use real models on real or synthetic video."""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

import qwerty.orchestrator as orch
from conftest import FakePerception
from qwerty.compiler import MissingZoneError
from qwerty.config import SearchConfig
from qwerty.orchestrator import SearchRequest, SearchResult, run_search
from qwerty.schemas import CompiledPlan, FastRule, ModelVerdict
from qwerty.video_source import TimedFrame, VideoOpenError

FPS = 30.0


def write_clip(path: Path, n=120, size=(320, 240)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
    for i in range(n):
        img = np.zeros((size[1], size[0], 3), np.uint8)
        img[:, :, 1] = (i * 3) % 256
        w.write(img)
    w.release()
    return path


@pytest.fixture
def clip(tmp_path):
    return write_clip(tmp_path / "clip.mp4")


def car(tid, bbox, **kw):
    return {"id": tid, "class_name": "car", "bbox": [float(v) for v in bbox], **kw}


def collision_script(pre=30, post=70):
    frames = [[car(1, [100, 200, 160, 250])] for _ in range(pre)]
    for f in range(10):
        frames.append([
            car(1, [100, 200, 160, 250], pos_3d=(-2.0, 0.0, 20.0), velocity_3d=(1.0, 0.0, 0.0)),
            car(2, [200 - f * 5, 200, 260 - f * 5, 250], pos_3d=(2.0 - f * 0.3, 0.0, 20.0), velocity_3d=(-3.0, 0.0, 0.0)),
        ])
    for f in range(10, 20):
        frames.append([
            car(1, [120, 200, 180, 250], pos_3d=(-0.5, 0.0, 20.0), velocity_3d=(0.2, 0.0, 0.0), acceleration_3d=(-4.0, 0.0, 0.0)),
            car(2, [140, 200, 200, 250], pos_3d=(0.2, 0.0, 20.2), velocity_3d=(-0.3, 0.0, 0.0), acceleration_3d=(5.0, 0.0, 0.0)),
        ])
    frames += [[] for _ in range(post)]
    return frames


def cfg(tmp_path, **vlm):
    c = SearchConfig()
    c.out_dir = str(tmp_path / "runs")
    c.semantic.drain_timeout_sec = 5.0
    for k, v in vlm.items():
        setattr(c.vlm, k, v)
    return c


def collision_compiled():
    return CompiledPlan(yolo_classes=["car"], fast_rules=[FastRule(type="collision_ttc", subject="car")],
                        needs_semantic_scan=False, vlm_rubric="two vehicles collide", event_labels=["collision"])


def verdict():
    return ModelVerdict(is_anomaly=True, anomaly_type="collision", severity="high", confidence=0.9,
                        reasoning="contact", evidence_tile=2, first_tile=1, last_tile=4)


def run_dir_of(tmp_path) -> Path:
    dirs = [d for d in (tmp_path / "runs").iterdir() if d.is_dir() and d.name != "cache"]
    assert len(dirs) == 1
    return dirs[0]


def test_end_to_end_with_fakes(tmp_path, clip, fake_vlm):
    fake_vlm.queue(collision_compiled())
    fake_vlm.always(verdict())
    seen = []
    res = run_search(SearchRequest(video=str(clip), prompt="car collision"), cfg(tmp_path), vlm=fake_vlm,
                     perception=FakePerception(collision_script()), on_incident=seen.append)
    assert isinstance(res, SearchResult) and res.plan.source == "llm"
    assert len(res.incidents) == 1 and res.incidents[0].verdict.verification_status == "vlm_verified"
    assert res.incidents[0].end_sec > res.incidents[0].start_sec
    assert seen and seen[0].verdict.anomaly_type == "collision"
    lanes = [r.lane for r in fake_vlm.requests]
    assert lanes[0] == "compile" and "verify" in lanes
    d = res.run_dir
    for name in ("plan.json", "incidents.json", "incidents.csv", "incidents.jsonl", "summary.json", "run.log"):
        assert (d / name).is_file(), name
    assert json.loads((d / "plan.json").read_text())["yolo_classes"] == ["car"]


def test_run_completes_when_vlm_fails(tmp_path, clip, fake_vlm):
    fake_vlm.always(None, error="timeout")
    res = run_search(SearchRequest(video=str(clip), prompt="car collision"), cfg(tmp_path), vlm=fake_vlm,
                     perception=FakePerception(collision_script()))
    rule = [i for i in res.incidents if i.verdict.mode == "fast_rule"]
    assert len(rule) == 1 and rule[0].verdict.verification_status == "unverified_deterministic_fallback"
    assert res.summary["vlm_last_error"] == "timeout"
    assert res.summary["plan_source"] == "keyword_fallback" and res.summary["plan_source_reason"] == "timeout"


def test_local_only_never_calls_vlm(tmp_path, clip, fake_vlm):
    res = run_search(SearchRequest(video=str(clip), prompt="car collision"), cfg(tmp_path, local_only=True),
                     vlm=fake_vlm, perception=FakePerception(collision_script()))
    assert fake_vlm.requests == [] and res.summary["plan_source_reason"] == "local_only"
    assert [i.verdict.verification_status for i in res.incidents if i.verdict.mode == "fast_rule"] == \
        ["unverified_deterministic_fallback"]


class FakeSource:
    def __init__(self, video, process_fps=30.0, n=120, interrupt_at=None, live=False):
        self.width, self.height = 320, 240
        self.src_fps = self.process_fps = 30.0
        self.stride = 1
        self.is_live = live
        self.drops = 3 if live else 0
        self.total_frames = None if live else n
        self.n, self.interrupt_at = n, interrupt_at
        self.closed = False

    def __iter__(self):
        for i in range(self.n):
            if self.interrupt_at is not None and i == self.interrupt_at:
                raise KeyboardInterrupt
            yield TimedFrame(np.zeros((240, 320, 3), np.uint8), i / 30.0, i)

    def close(self):
        self.closed = True


def test_ctrl_c_writes_partial_report(tmp_path, fake_vlm, monkeypatch):
    made = []

    def factory(video, process_fps=30.0):
        made.append(FakeSource(video, process_fps, interrupt_at=50))
        return made[-1]

    monkeypatch.setattr(orch, "VideoSource", factory)
    fake_vlm.always(None, error="timeout")
    with pytest.raises(KeyboardInterrupt):
        run_search(SearchRequest(video="x.mp4", prompt="car collision"), cfg(tmp_path), vlm=fake_vlm,
                   perception=FakePerception(collision_script()))
    d = run_dir_of(tmp_path)
    summary = json.loads((d / "summary.json").read_text())
    assert summary["interrupted"] is True and summary["frames"] == 50
    assert (d / "incidents.json").is_file() and made[0].closed


class BrokenPerception(FakePerception):
    def configure(self, width, height, fps):
        raise RuntimeError("model failed to load")


def test_setup_failure_releases_the_source_and_log(tmp_path, fake_vlm, monkeypatch):
    import logging

    made = []
    monkeypatch.setattr(orch, "VideoSource", lambda video, process_fps=30.0: made.append(FakeSource(video)) or made[-1])
    before = list(logging.getLogger("qwerty").handlers)
    with pytest.raises(RuntimeError, match="model failed"):
        run_search(SearchRequest(video="x.mp4", prompt="car collision"), cfg(tmp_path, local_only=True),
                   vlm=fake_vlm, perception=BrokenPerception([]))
    assert made[0].closed
    assert logging.getLogger("qwerty").handlers == before


def test_max_frames_and_progress(tmp_path, clip, fake_vlm):
    calls = []
    res = run_search(SearchRequest(video=str(clip), prompt="car collision", max_frames=40),
                     cfg(tmp_path, local_only=True), vlm=fake_vlm, perception=FakePerception([]),
                     progress=lambda done, total: calls.append((done, total)))
    assert res.summary["frames"] == 40 and calls[-1] == (40, 40) and calls[0] == (10, 40)


def test_missing_zone_is_a_clear_error(tmp_path, clip):
    with pytest.raises(MissingZoneError) as e:
        run_search(SearchRequest(video=str(clip), prompt="person entering the loading bay zone"),
                   cfg(tmp_path, local_only=True), perception=FakePerception([]))
    assert "--zone" in str(e.value)


def test_requires_prompt_or_photo(tmp_path, clip):
    with pytest.raises(ValueError):
        run_search(SearchRequest(video=str(clip)), cfg(tmp_path), perception=FakePerception([]))


def test_unreadable_video_raises(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(VideoOpenError):
        run_search(SearchRequest(video=str(bad), prompt="car"), cfg(tmp_path, local_only=True),
                   perception=FakePerception([]))


def test_offline_only_preset_refuses_live(tmp_path, monkeypatch):
    c = cfg(tmp_path, local_only=True)
    c.offline_only = True
    with pytest.raises(ValueError):
        run_search(SearchRequest(video="rtsp://camera/stream", prompt="car"), c, perception=FakePerception([]))
    monkeypatch.setattr(orch, "VideoSource", lambda v, process_fps=30.0: FakeSource(v, n=10, live=True))
    res = run_search(SearchRequest(video="rtsp://camera/stream", prompt="car", allow_slow=True), c,
                     perception=FakePerception([]))
    assert res.summary["frames"] == 10 and res.summary["live_drops"] == 3


def test_recorded_files_keep_every_scan_and_live_sources_do_not(tmp_path, monkeypatch):
    made = []

    class Spy(orch.SemanticWorker):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            made.append(kw.get("recorded"))

    monkeypatch.setattr(orch, "SemanticWorker", Spy)
    for live in (False, True):
        monkeypatch.setattr(orch, "VideoSource", lambda v, process_fps=30.0, live=live: FakeSource(v, n=10, live=live))
        run_search(SearchRequest(video="x.mp4", prompt="car"), cfg(tmp_path / str(live), local_only=True),
                   perception=FakePerception([]))
    assert made == [True, False]


class DogEmbedder:
    """Zero-shot stub: the photo is a dog; every crop is a little like it."""

    def __init__(self):
        from qwerty.compiler import COCO_CLASSES
        self.names = COCO_CLASSES
        self.released = False

    def embed_images(self, images):
        out = []
        for im in images:
            v = np.zeros(len(self.names))
            v[self.names.index("dog")] = 1.0 if im.shape[0] == 64 else 0.3
            v[self.names.index("cat")] = 0.0 if im.shape[0] == 64 else 0.95
            out.append(v / np.linalg.norm(v))
        return np.stack(out)

    def embed_text(self, texts):
        if self.released:
            raise RuntimeError("released")
        return np.eye(len(texts), len(self.names))

    def release_text_tower(self):
        self.released = True


def test_photo_only_uses_classified_classes(tmp_path, clip):
    ref = tmp_path / "dog.png"
    cv2.imwrite(str(ref), np.full((64, 64, 3), 120, np.uint8))
    emb = DogEmbedder()
    res = run_search(SearchRequest(video=str(clip), ref_image=str(ref)), cfg(tmp_path, local_only=True),
                     perception=FakePerception([]), embedder=emb)
    assert "dog" in res.plan.yolo_classes and emb.released


def test_photo_only_reports_matches_not_every_object(tmp_path, clip):
    ref = tmp_path / "dog.png"
    cv2.imwrite(str(ref), np.full((64, 64, 3), 120, np.uint8))
    dogs = [[dict(car(1, [100, 100, 160, 160]), class_name="dog", class_id=0)] for _ in range(60)]
    res = run_search(SearchRequest(video=str(clip), ref_image=str(ref)), cfg(tmp_path, local_only=True),
                     perception=FakePerception(dogs), embedder=DogEmbedder())
    assert res.plan.fast_rules == [] and res.plan.needs_semantic_scan is False
    assert all(i["mode"] == "visual_match" for i in res.incidents)


def test_summary_has_stage_ms_and_stride(tmp_path, clip, fake_vlm):
    res = run_search(SearchRequest(video=str(clip), prompt="car collision"), cfg(tmp_path, local_only=True),
                     vlm=fake_vlm, perception=FakePerception(collision_script()))
    s = res.summary
    for key in ("frames", "duration_sec", "src_fps", "process_fps", "stride", "avg_fps", "stage_ms", "live_drops",
                "vlm_calls_by_lane", "spent_by_lane", "spent_usd", "vlm_last_error", "dropped_scans",
                "overflow_unverified", "drain_unverified", "incidents", "rejected", "plan_source",
                "plan_source_reason", "interrupted", "scans", "failed_scans"):
        assert key in s, key
    assert s["stride"] == 1 and s["frames"] == 120 and s["interrupted"] is False
    assert {"perception", "rules", "semantic", "results"} <= set(s["stage_ms"])
    assert set(s["stage_ms"]["perception"]) >= {"p50", "p95"}
    on_disk = json.loads((res.run_dir / "summary.json").read_text())
    assert on_disk["frames"] == 120 and on_disk["incidents"] == len(res.incidents)


def test_run_log_has_no_secrets(tmp_path, clip, fake_vlm, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-secret-value")
    run_search(SearchRequest(video=str(clip), prompt="car collision"), cfg(tmp_path, local_only=True),
               vlm=fake_vlm, perception=FakePerception(collision_script()))
    for p in run_dir_of(tmp_path).rglob("*"):
        if p.is_file() and p.suffix in {".json", ".jsonl", ".log", ".csv"}:
            assert "sk-ant-test-secret-value" not in p.read_text(errors="ignore")


# ------------------------------------------------------------------------- slow


def _load_generator():
    spec = importlib.util.spec_from_file_location("gen_stream", "scripts/generate_synthetic_stream.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.generate_synthetic_collision_feed


@pytest.mark.slow
def test_synthetic_collision_single_incident_offline(tmp_path):
    gen = _load_generator()
    path = tmp_path / "synthetic.mp4"
    writer = None
    for f in gen():
        if writer is None:
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (f.shape[1], f.shape[0]))
        writer.write(f)
    writer.release()
    c = cfg(tmp_path, local_only=True)
    c.fast.tracker = "historical_iou"
    c.base.yolo.synthetic_fallback = True
    res = run_search(SearchRequest(video=str(path), prompt="car collision"), c)
    print("\nincidents:", [(i.verdict.mode, i.start_sec, i.end_sec) for i in res.incidents])
    print("stage_ms:", res.summary["stage_ms"])
    assert len(res.incidents) == 1 and 4.5 <= res.incidents[0].start_sec <= 5.0


@pytest.mark.slow
@pytest.mark.parametrize("tracker", ["bytetrack", "historical_iou"])
@pytest.mark.parametrize("camera_mode", ["dashcam", "cctv"])
def test_normal_traffic_has_no_collision(tmp_path, camera_mode, tracker):
    video = Path("assets/realtime.mp4")
    if not video.exists():
        pytest.skip("assets/realtime.mp4 not present")
    c = cfg(tmp_path, local_only=True)
    c.fast.camera_mode, c.fast.tracker = camera_mode, tracker
    res = run_search(SearchRequest(video=str(video), prompt="car collision", max_frames=300), c)
    print("\nincidents:", [(i.verdict.mode, i.verdict.anomaly_type, i.start_sec) for i in res.incidents])
    print("stage_ms:", res.summary["stage_ms"], "avg_fps:", res.summary["avg_fps"])
    assert [i for i in res.incidents if i.verdict.anomaly_type == "collision"] == []


class RecordingWriter:
    def __init__(self, *args):
        self.args, self.frames, self.released = args, [], False

    def write(self, img):
        time.sleep(0.05)  # slow disk
        self.frames.append(int(img[0, 0, 0]))

    def release(self):
        self.released = True


def test_annotated_video_is_written_off_the_frame_loop(monkeypatch):
    made = []
    monkeypatch.setattr(orch.cv2, "VideoWriter", lambda *a: made.append(RecordingWriter(*a)) or made[-1])
    out = orch.AnnotatedVideo("o.mp4", fps=10.0)
    t0 = time.perf_counter()
    for k, t in enumerate([0.0, 0.1, 0.35, 0.4]):  # 0.35: a slow live frame, so 0.2 and 0.3 repeat frame 1
        out.put(np.full((8, 8, 3), k, np.uint8), t)
    assert time.perf_counter() - t0 < 0.05  # enqueue only
    out.close()
    w = made[0]
    assert w.args[2] == 10.0 and w.released
    assert w.frames == [0, 1, 1, 1, 3]  # one frame per 0.1 s of video time; 2 at 0.35 became 0.4's slot


def test_clip_vram_check_leaves_room_for_the_detector():
    """CLIP is loaded before the detector, so its free-VRAM check must count what the detector will take."""
    from qwerty.config import apply_preset

    base = SearchConfig()
    assert orch._clip_cpu_threshold_gb(base, detector_pending=False) == base.matcher.cpu_below_free_vram_gb
    assert orch._clip_cpu_threshold_gb(base, detector_pending=True) == pytest.approx(1.5 + 0.25)
    assert orch._clip_cpu_threshold_gb(apply_preset(base, "max"), detector_pending=True) == pytest.approx(1.5 + 0.5)


def _inc(status, reasoning="r"):
    from qwerty.schemas import Incident, IncidentVerdict
    v = IncidentVerdict(is_anomaly=True, mode="fast_rule", anomaly_type="fight", severity="medium", confidence=0.5,
                        reasoning=reasoning, evidence_timestamp="00:01.000", verification_status=status)
    return Incident(incident_id=1, verdict=v, track_ids=[], start_sec=1.0, peak_sec=1.0, end_sec=2.0,
                    start_timestamp="00:01.000", peak_timestamp="00:01.000", end_timestamp="00:02.000")


def test_run_warnings_name_every_silent_degradation():
    assert orch.run_warnings({}) == []
    ok = {"plan_source": "llm", "plan_source_reason": "", "scans": 6, "failed_scans": 0, "dropped_scans": 0,
          "vlm_last_error": None}
    assert orch.run_warnings(ok, [_inc("vlm_verified")]) == []
    # Asked for no VLM: nothing degraded.
    offline = ok | {"plan_source": "keyword_fallback", "plan_source_reason": "local_only", "vlm_last_error": "local_only"}
    assert orch.run_warnings(offline, [_inc("unverified_deterministic_fallback")]) == []
    # A photo search uses the keyword plan on purpose (no reason): nothing degraded.
    assert orch.run_warnings(ok | {"plan_source": "keyword_fallback"}) == []
    bad = ok | {"plan_source": "keyword_fallback", "plan_source_reason": "api_error:RateLimitError",
                "failed_scans": 2, "dropped_scans": 1, "vlm_last_error": "timeout"}
    unverified = lambda err: _inc("unverified_deterministic_fallback", f"not verified: {err}")
    w = orch.run_warnings(bad, [unverified("api_error:RateLimitError"), _inc("vlm_verified")])
    assert w == ["The VLM could not read the prompt (api_error:RateLimitError), so a simpler keyword plan was used.",
                 "3 of 6 scans got no answer, so part of the video was not checked.",
                 "1 incident could not be checked by the VLM (api_error:RateLimitError)."]
    two = orch.run_warnings(ok, [unverified("budget")] * 2)
    assert two == ["2 incidents could not be checked by the VLM (budget)."]
    # Each incident names its own reason, not the run's last error; a healthy but busy VLM is reported too.
    mixed = orch.run_warnings(ok | {"vlm_last_error": "timeout"},
                              [unverified("verify_queue_full"), unverified("drain_timeout"), unverified("not_requested")])
    assert mixed == ["1 incident could not be checked by the VLM (the VLM was too busy).",
                     "1 incident could not be checked by the VLM (the run ended before the VLM answered)."]


def test_run_warnings_are_one_calm_note_when_no_vlm_key_is_set():
    off = {"plan_source": "keyword_fallback", "plan_source_reason": "unavailable:no_credentials", "scans": 5,
           "failed_scans": 5, "dropped_scans": 0, "vlm_last_error": "unavailable:no_credentials"}
    inc = _inc("unverified_deterministic_fallback", "not verified: unavailable:no_credentials")
    assert orch.run_warnings(off, [inc, inc]) == [
        "No VLM key was found, so only the local checks ran and every result is unverified."]
    # A different failure next to it is still reported.
    other = _inc("unverified_deterministic_fallback", "not verified: budget")
    assert orch.run_warnings(off, [inc, other])[1:] == ["1 incident could not be checked by the VLM (budget)."]


def test_run_warnings_say_the_search_does_not_count():
    ok = {"plan_source": "llm", "plan_source_reason": "", "scans": 0, "failed_scans": 0, "dropped_scans": 0}
    w = orch.run_warnings(ok | {"prompt": "how many cars are there in the video"})
    assert len(w) == 1 and "does not count" in w[0]
    assert orch.run_warnings(ok | {"prompt": "car collision"}) == []
