"""Jobs API: submit, poll, fetch results. The search itself is replaced by a stub runner."""

from __future__ import annotations

import json
import socket
import threading
import time
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from qwerty.api import server
from qwerty.api.server import create_app
from qwerty.config import SearchConfig
from qwerty.orchestrator import SearchResult
from qwerty.schemas import Incident, IncidentVerdict

MP4_HEAD = b"\x00\x00\x00\x18ftypmp42"
VIDEO = {"video": ("clip.mp4", MP4_HEAD + b"\x00" * 64, "video/mp4")}


def incident() -> Incident:
    v = IncidentVerdict(is_anomaly=True, mode="fast_rule", anomaly_type="collision", severity="high", confidence=0.7,
                        reasoning="r", evidence_timestamp="00:00:01.000", verification_status="unverified_deterministic_fallback")
    return Incident(incident_id=1, verdict=v, track_ids=[1, 2], start_sec=1.0, peak_sec=1.2, end_sec=2.0,
                    start_timestamp="00:00:01.000", peak_timestamp="00:00:01.200", end_timestamp="00:00:02.000",
                    snapshot_paths=["snapshots/1_during.jpg"])


class Runner:
    """Stands in for run_search: writes one snapshot and returns one incident."""

    def __init__(self, error: Exception | None = None, delay: float = 0.0):
        self.error, self.delay = error, delay
        self.requests, self.configs, self.video_bytes = [], [], []
        self.running = self.peak = 0
        self.gate = threading.Event()
        self.gate.set()
        self._lock = threading.Lock()

    def __call__(self, request, cfg, progress=None):
        with self._lock:
            self.running += 1
            self.peak = max(self.peak, self.running)
            n = len(self.requests)
            self.requests.append(request)
            self.configs.append(cfg)
        try:
            path = Path(str(request.video))
            self.video_bytes.append(path.read_bytes() if path.is_file() else None)
            if progress is not None:
                progress(10, None)
            self.gate.wait(10)
            time.sleep(self.delay)
            if self.error is not None:
                raise self.error
            run_dir = Path(cfg.out_dir) / f"run{n}-{uuid.uuid4().hex}"
            (run_dir / "snapshots").mkdir(parents=True)
            (run_dir / "snapshots" / "1_during.jpg").write_bytes(b"jpeg-bytes")
            return SearchResult(run_dir, None, [incident()], {})
        finally:
            with self._lock:
                self.running -= 1


def make_client(tmp_path, runner=None, **kw):
    kw.setdefault("token", None)
    return TestClient(create_app(runner=runner or Runner(), runs_dir=tmp_path / "runs", **kw),
                      base_url="http://127.0.0.1:8000")


def submit(client, files=VIDEO, **data):
    data.setdefault("prompt", "car collision")
    return client.post("/jobs", files=files, data={k: v for k, v in data.items() if v is not None})


def wait(client, job_id, headers=None):
    end = time.monotonic() + 10
    while time.monotonic() < end:
        body = client.get(f"/jobs/{job_id}", headers=headers or {}).json()
        if body["status"] in ("done", "failed"):
            return body
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def done_job(client, **data):
    job_id = submit(client, **data).json()["job_id"]
    assert wait(client, job_id)["status"] == "done"
    return job_id


def test_job_lifecycle(tmp_path):
    runner = Runner()
    with make_client(tmp_path, runner) as client:
        r = submit(client, preset="fast", ref_hint="van", camera="cctv",
                   files={**VIDEO, "ref_image": ("p.png", b"png-bytes", "image/png")})
        assert r.status_code == 202
        job_id = r.json()["job_id"]
        assert wait(client, job_id) == {"status": "done", "progress": {"frames": 10}, "error": None, "warnings": []}
        [inc] = client.get(f"/jobs/{job_id}/incidents").json()
        assert inc["verdict"]["anomaly_type"] == "collision" and inc["track_ids"] == [1, 2]
    req, cfg = runner.requests[0], runner.configs[0]
    assert req.prompt == "car collision" and req.ref_hint == "van" and Path(req.ref_image).suffix == ".png"
    assert cfg.fast.imgsz == 480 and cfg.fast.camera_mode == "cctv" and Path(cfg.out_dir) == tmp_path / "runs"
    assert runner.video_bytes[0] == VIDEO["video"][1]


def test_uploads_are_deleted_unless_kept(tmp_path):
    with make_client(tmp_path) as client:
        job_id = done_job(client)
    assert not (tmp_path / "runs" / "uploads" / job_id).exists()
    with make_client(tmp_path, keep_uploads=True) as client:
        job_id = done_job(client)
    assert (tmp_path / "runs" / "uploads" / job_id / "video.mp4").is_file()


def test_client_file_names_never_reach_the_disk_path(tmp_path):
    runner = Runner()
    with make_client(tmp_path, runner) as client:
        done_job(client, files={"video": ("../../evil.exe", MP4_HEAD, "video/mp4")})
    video = Path(runner.requests[0].video)
    assert video.name == "video.mp4" and video.parent.parent == tmp_path / "runs" / "uploads"


def test_requires_video(tmp_path):
    with make_client(tmp_path) as client:
        assert client.post("/jobs", data={"prompt": "car collision"}).status_code == 422
        assert submit(client, video_url="http://camera.example/x").status_code == 422  # both given


def test_requires_prompt_or_photo(tmp_path):
    with make_client(tmp_path) as client:
        assert submit(client, prompt="  ").status_code == 422
        r = submit(client, prompt=None, files={**VIDEO, "ref_image": ("p.png", b"png", "image/png")})
        assert r.status_code == 202


@pytest.mark.parametrize("fields", [
    {"zones": "not json"},
    {"zones": "[[0,0],[1,0],[1,1]]"},
    {"zones": '{"door": [[0,0],[1,1]]}'},
    {"zones": '{"door": [[0,0],[1,0],[2,1]]}'},
    {"zones": '{"door": [[0,0],[1,0],["a",1]]}'},
    {"zones": '{"door": [[0,0],[1,0],[NaN,1]]}'},
    {"preset": "ultra"},
    {"camera": "drone"},
])
def test_bad_fields_are_422(tmp_path, fields):
    with make_client(tmp_path) as client:
        assert submit(client, **fields).status_code == 422
    assert not list((tmp_path / "runs" / "uploads").glob("*"))  # nothing left behind


def test_prompt_that_needs_a_zone(tmp_path):
    runner = Runner()
    with make_client(tmp_path, runner) as client:
        r = submit(client, prompt="someone enters the restricted zone")
        assert r.status_code == 422 and '"name": [[x, y]' in r.json()["detail"]
        assert submit(client, prompt="someone enters the restricted zone",
                      zones='{"door": [[0,0],[1,0],[1,1]]}').status_code == 202
        wait_for = time.monotonic() + 5
        while not runner.requests and time.monotonic() < wait_for:
            time.sleep(0.02)
    assert runner.requests[0].zones == {"door": [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]}


PLAYLIST = b"#EXTM3U\n#EXT-X-TARGETDURATION:10\n#EXTINF:10,\n/srv/cctv/archive.mp4\n#EXT-X-ENDLIST\n"


@pytest.mark.parametrize("content", [PLAYLIST, b"\xef\xbb\xbf" + PLAYLIST, b"ffconcat version 1.0\nfile /a.mp4\n",
                                     b"just some text"])
def test_upload_that_is_not_a_video_container_is_refused(tmp_path, content):
    """A playlist named .mp4 would make the decoder open other files on the server."""
    with make_client(tmp_path) as client:
        r = submit(client, files={"video": ("clip.mp4", content, "video/mp4")})
        assert r.status_code == 422 and "video file" in r.json()["detail"]
    assert not list((tmp_path / "runs" / "uploads").glob("*/*"))


@pytest.mark.parametrize("head", [b"\x00\x00\x00\x18ftypmp42", b"\x00\x00\x00\x08wide", b"RIFF\x00\x00\x00\x00AVI LIST",
                                  b"\x1a\x45\xdf\xa3\x01"])
def test_common_video_containers_are_accepted(tmp_path, head):
    with make_client(tmp_path) as client:
        r = submit(client, files={"video": ("clip.mp4", head + b"\x00" * 64, "video/mp4")})
        assert r.status_code == 202, r.text


def test_upload_too_large_413(tmp_path):
    with make_client(tmp_path, max_upload_mb=1) as client:
        r = submit(client, files={"video": ("clip.mp4", b"\x00" * (2 * 1024 * 1024), "video/mp4")})
        assert r.status_code == 413
    assert not list((tmp_path / "runs" / "uploads").glob("*"))


@pytest.mark.parametrize("declared", [True, False])
def test_request_body_is_capped_before_it_is_parsed(tmp_path, monkeypatch, declared):
    monkeypatch.setattr(server, "BODY_OVERHEAD_BYTES", 1024)
    head = (b'--b\r\nContent-Disposition: form-data; name="video"; filename="c.mp4"\r\n\r\n')
    body = head + b"\x00" * (3 * 1024 * 1024) + b"\r\n--b--\r\n"
    content = body if declared else (body[i:i + 65536] for i in range(0, len(body), 65536))  # chunked
    with make_client(tmp_path, max_upload_mb=1) as client:
        r = client.post("/jobs", content=content, headers={"Content-Type": "multipart/form-data; boundary=b"})
    assert r.status_code == 413


def test_video_url_disabled_by_default(tmp_path):
    with make_client(tmp_path) as client:
        assert submit(client, files=None, video_url="http://camera.example/x").status_code == 422


def _resolves_to(monkeypatch, *addresses):
    def fake(host, port, *a, **kw):
        return [(socket.AF_INET6 if ":" in ip else socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port or 0))
                for ip in addresses]

    monkeypatch.setattr(server.socket, "getaddrinfo", fake)


@pytest.mark.parametrize("url", ["http://127.0.0.1/x", "file:///C:/x", "ftp://camera.example/x", "http://",
                                 "http://169.254.169.254/latest", "http://[::1]/x", "rtsp://10.0.0.4/x"])
def test_video_url_private_host_rejected(tmp_path, url):
    with make_client(tmp_path, allow_url=True) as client:
        assert submit(client, files=None, video_url=url).status_code == 422


@pytest.mark.parametrize("addresses", [["93.184.216.34", "10.0.0.1"], ["::ffff:127.0.0.1"], ["100.64.0.1"],
                                       ["224.0.0.1"]])
def test_video_url_rejected_unless_every_address_is_public(tmp_path, monkeypatch, addresses):
    _resolves_to(monkeypatch, *addresses)
    with make_client(tmp_path, allow_url=True) as client:
        assert submit(client, files=None, video_url="http://camera.example/x").status_code == 422


def test_video_url_public_host_accepted_and_capped(tmp_path, monkeypatch):
    _resolves_to(monkeypatch, "93.184.216.34")
    runner = Runner()
    with make_client(tmp_path, runner, allow_url=True) as client:
        r = submit(client, files=None, video_url="rtsp://camera.example/x")
        assert r.status_code == 202 and wait(client, r.json()["job_id"])["status"] == "done"
        # offline-only preset on a live source
        assert submit(client, files=None, video_url="rtsp://camera.example/x", preset="max").status_code == 422
    req = runner.requests[0]
    assert req.video == "rtsp://camera.example/x" and req.max_frames == server.URL_MAX_FRAMES


def test_nested_file_served(tmp_path):
    with make_client(tmp_path) as client:
        job_id = done_job(client)
        r = client.get(f"/jobs/{job_id}/files/snapshots/1_during.jpg")
        assert r.status_code == 200 and r.content == b"jpeg-bytes"
        assert client.get(f"/jobs/{job_id}/files/snapshots/nope.jpg").status_code == 404
        assert client.get(f"/jobs/{job_id}/files/snapshots").status_code == 404


@pytest.mark.parametrize("name", ["..%2F..%2Fsecret", "snapshots%2F..%2F..%2F..%2Fsecret", "C:%5Cx",
                                  "%2Fetc%2Fpasswd", "a%00b", "..%5C..%5Csecret"])
def test_path_traversal_blocked(tmp_path, name):
    (tmp_path / "secret").write_text("no")
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "secret").write_text("no")
    with make_client(tmp_path) as client:
        job_id = done_job(client)
        assert client.get(f"/jobs/{job_id}/files/{name}").status_code == 400


@pytest.mark.parametrize("job_id", ["nope", "0" * 32, "..%5C..%5Cx"])
def test_unknown_job_is_404(tmp_path, job_id):
    with make_client(tmp_path) as client:
        for tail in ("", "/incidents", "/files/run.log"):
            assert client.get(f"/jobs/{job_id}{tail}").status_code == 404


def test_results_are_409_until_done(tmp_path):
    runner = Runner()
    runner.gate.clear()
    with make_client(tmp_path, runner) as client:
        job_id = submit(client).json()["job_id"]
        assert client.get(f"/jobs/{job_id}/incidents").status_code == 409
        assert client.get(f"/jobs/{job_id}/files/run.log").status_code == 409
        runner.gate.set()
        assert wait(client, job_id)["status"] == "done"


def test_token_required_when_set(tmp_path):
    ok = {"Authorization": "Bearer s3cret"}
    with make_client(tmp_path, token="s3cret") as client:
        assert submit(client).status_code == 401
        assert client.get("/jobs/" + "0" * 32).status_code == 401
        assert client.get("/jobs/" + "0" * 32, headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.get("/jobs/" + "0" * 32, headers=ok).status_code == 404
        r = client.post("/jobs", files=VIDEO, data={"prompt": "car collision"}, headers=ok)
        assert r.status_code == 202
        wait(client, r.json()["job_id"], headers=ok)
    assert not list((tmp_path / "runs" / "uploads").glob("*"))


def test_token_defaults_to_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("QWERTY_API_TOKEN", "from-env")
    with TestClient(create_app(runner=Runner(), runs_dir=tmp_path / "runs"), base_url="http://127.0.0.1") as client:
        assert client.get("/jobs/" + "0" * 32).status_code == 401


def test_other_web_pages_cannot_submit_jobs(tmp_path):
    with make_client(tmp_path) as client:
        for origin in ("https://evil.example", "null"):
            r = client.post("/jobs", files=VIDEO, data={"prompt": "car collision"}, headers={"Origin": origin})
            assert r.status_code == 403
        r = client.post("/jobs", files=VIDEO, data={"prompt": "car collision"},
                        headers={"Origin": "http://127.0.0.1:8000"})
        assert r.status_code == 202


def _client_at(tmp_path, base_url, **kw):
    kw.setdefault("token", None)
    return TestClient(create_app(runner=Runner(), runs_dir=tmp_path / "runs", **kw), base_url=base_url)


def test_rebound_host_is_refused_without_a_token(tmp_path):
    """DNS rebinding: a page at evil.example resolves its own name to 127.0.0.1, so Origin and Host agree."""
    with _client_at(tmp_path, "http://evil.example:8000") as client:
        r = client.post("/jobs", files=VIDEO, data={"prompt": "car collision"},
                        headers={"Origin": "http://evil.example:8000"})
        assert r.status_code == 403
        assert client.get("/jobs/" + "0" * 32).status_code == 403
        assert client.get("/").status_code == 200  # the page itself holds no data
    assert not list((tmp_path / "runs" / "uploads").glob("*/*"))


@pytest.mark.parametrize("host", ["127.0.0.1:8000", "localhost:8000", "[::1]:8000", "LOCALHOST", "127.0.0.1"])
def test_loopback_hosts_are_accepted_without_a_token(tmp_path, host):
    with make_client(tmp_path) as client:
        r = client.post("/jobs", files=VIDEO, data={"prompt": "car collision"}, headers={"Host": host})
        assert r.status_code == 202, r.text


def test_extra_hosts_and_any_host_with_a_token(tmp_path):
    with _client_at(tmp_path, "http://qwerty.lan:8000", allowed_hosts=["qwerty.lan"]) as client:
        assert submit(client).status_code == 202
    with _client_at(tmp_path, "http://proxy.example", token="s3cret") as client:
        r = client.post("/jobs", files=VIDEO, data={"prompt": "car collision"},
                        headers={"Authorization": "Bearer s3cret"})
        assert r.status_code == 202


def test_queue_is_capped(tmp_path):
    runner = Runner()
    runner.gate.clear()  # the first job runs and blocks; the rest wait in the queue
    with make_client(tmp_path, runner=runner) as client:
        codes = [submit(client).status_code for _ in range(1 + server.MAX_QUEUED_JOBS)]
        assert codes == [202] * (1 + server.MAX_QUEUED_JOBS)
        r = submit(client)
        assert r.status_code == 429 and "queue" in r.json()["detail"]
        assert len(list((tmp_path / "runs" / "uploads").glob("*"))) == 1 + server.MAX_QUEUED_JOBS
        runner.gate.set()


def test_restart_marks_running_failed(tmp_path):
    jobs = tmp_path / "runs" / "jobs"
    jobs.mkdir(parents=True)
    ids = {"running": "a" * 32, "queued": "b" * 32, "done": "c" * 32}
    for status, job_id in ids.items():
        (jobs / f"{job_id}.json").write_text(json.dumps({"job_id": job_id, "status": status, "progress": {"frames": 3},
                                                         "error": None, "run_dir": None, "incidents": []}))
    (jobs / "junk.json").write_text("{not json")
    with make_client(tmp_path) as client:
        for status in ("running", "queued"):
            body = client.get(f"/jobs/{ids[status]}").json()
            assert body["status"] == "failed" and body["error"] == "server restarted"
        assert client.get(f"/jobs/{ids['done']}").json()["status"] == "done"


def test_jobs_run_one_at_a_time(tmp_path):
    runner = Runner(delay=0.05)
    with make_client(tmp_path, runner) as client:
        ids = [submit(client, prompt=f"job {i}").json()["job_id"] for i in range(3)]
        for job_id in ids:
            assert wait(client, job_id)["status"] == "done"
    assert runner.peak == 1 and [r.prompt for r in runner.requests] == ["job 0", "job 1", "job 2"]


def test_failed_job_reports_error(tmp_path):
    runner = Runner(error=RuntimeError("cannot open video source: 'rtsp://admin:pw@cam/x'"))
    with make_client(tmp_path, runner) as client:
        body = wait(client, submit(client).json()["job_id"])
        assert body["status"] == "failed" and "cannot open video source" in body["error"]
        assert "admin:pw" not in body["error"]
        runner.error = None
        done_job(client)  # the worker survives a failed job


def test_old_jobs_are_read_from_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "MAX_JOBS_IN_MEMORY", 2)
    with make_client(tmp_path) as client:
        ids = [done_job(client) for _ in range(4)]
        assert len(client.app.state.jobs._jobs) <= 2
        assert client.get(f"/jobs/{ids[0]}").json()["status"] == "done"
        assert len(client.get(f"/jobs/{ids[0]}/incidents").json()) == 1


def test_zone_error_during_a_job_explains_the_api_format(tmp_path):
    from qwerty.compiler import MissingZoneError

    with make_client(tmp_path, Runner(error=MissingZoneError("loading bay"))) as client:
        body = wait(client, submit(client).json()["job_id"])
    assert body["status"] == "failed" and "loading bay" in body["error"]
    assert "--zone" not in body["error"] and "zones is JSON" in body["error"]


def test_reference_photo_has_its_own_size_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "MAX_REF_IMAGE_MB", 1)
    with make_client(tmp_path) as client:
        big = ("p.png", b"\x89PNG" + b"\x00" * (2 * 1024 * 1024), "image/png")
        r = submit(client, files={**VIDEO, "ref_image": big})
        assert r.status_code == 413 and "1 MB" in r.json()["detail"]
    assert not list((tmp_path / "runs" / "uploads").glob("*/*"))


def test_job_status_carries_run_warnings(tmp_path):
    class Degraded(Runner):
        def __call__(self, request, cfg, progress=None):
            res = super().__call__(request, cfg, progress)
            res.summary.update(plan_source="keyword_fallback", plan_source_reason="api_error:RateLimitError",
                               scans=4, failed_scans=4, dropped_scans=0, vlm_last_error="api_error:RateLimitError")
            return res
    with make_client(tmp_path, Degraded()) as client:
        body = wait(client, submit(client).json()["job_id"])
    assert body["status"] == "done"
    assert body["warnings"][0].startswith("The VLM could not read the prompt (api_error:RateLimitError)")
    assert "4 of 4 scans got no answer, so part of the video was not checked." in body["warnings"]


def test_keep_rejected_option_turns_verification_off_for_that_job(tmp_path):
    runner = Runner()
    with make_client(tmp_path, runner) as client:
        done_job(client, keep_rejected="on")
        done_job(client)
        assert submit(client, keep_rejected="maybe").status_code == 422
    assert [c.vlm.require_verification for c in runner.configs] == [False, True]
