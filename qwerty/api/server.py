"""Jobs API: submit a video search over HTTP, poll it, then fetch its incidents and files.

Run with: uvicorn qwerty.api.server:app --host 127.0.0.1 --port 8000
Set QWERTY_API_TOKEN to require ``Authorization: Bearer <token>`` on every request.

Jobs run one at a time on a single background thread, because the models share one small GPU.

The demo page at ``/`` and the files under ``/static`` hold no data and need no token; every request
the page makes for data carries it.

Video URLs are refused unless the app is created with ``allow_url=True``. The host must then resolve
only to public addresses. That is checked when the job is submitted; the video library resolves the
name again and follows HTTP redirects, so turn it on only for trusted callers.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import logging
import math
import mimetypes
import os
import queue
import re
import shutil
import socket
import threading
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Callable, Sequence
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import Headers, MutableHeaders

from qwerty.compiler import MissingZoneError, keyword_plan
from qwerty.config import SearchConfig, apply_preset
from qwerty.orchestrator import SearchRequest, run_search, run_warnings
from qwerty.video_source import mask_url

__all__ = ["app", "create_app"]

log = logging.getLogger("qwerty.api")

MAX_JOBS_IN_MEMORY = 50
BODY_OVERHEAD_BYTES = 32 * 1024 * 1024  # form fields, the reference photo and multipart framing
CHUNK_BYTES = 1024 * 1024
URL_MAX_FRAMES = 108_000  # a stream never ends by itself: one hour at 30 fps, then the next job runs
URL_SCHEMES = ("rtsp", "rtsps", "http", "https")
PRESETS = ("fast", "balanced", "max")
CAMERAS = ("dashcam", "cctv")
VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
ISO_BOX_TYPES = (b"ftyp", b"moov", b"mdat", b"free", b"wide", b"skip")  # first box of an MP4/MOV file
MATROSKA_MAGIC = b"\x1a\x45\xdf\xa3"
ZONE_FORMAT = 'zones is JSON {"name": [[x, y], [x, y], [x, y]]} with coordinates between 0 and 1'

STATIC_DIR = Path(__file__).resolve().parent / "static"
SECURITY_HEADERS = {
    "Content-Security-Policy": ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob:; "
                                "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}
# The Windows registry can map .js to text/plain, which nosniff would then block.
mimetypes.add_type("text/javascript", ".js")

_JOB_ID = re.compile(r"[0-9a-f]{32}")
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
MAX_QUEUED_JOBS = 4  # jobs waiting behind the running one
MAX_REF_IMAGE_MB = 25  # a reference photo, not a video
_ENV_TOKEN: Any = object()


# ---------------------------------------------------------------- request guard


class _Guard:
    """Checks that must happen before the upload is read: token, origin and total size."""

    def __init__(self, app: Any, token: str | None, max_body: int, hosts: tuple[str, ...] = LOOPBACK_HOSTS) -> None:
        self.app, self.token, self.max_body = app, token, max_body
        self.hosts = {h.lower() for h in hosts}

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        path = scope["path"]
        public = scope["method"] in ("GET", "HEAD") and (path == "/" or path.startswith("/static/"))
        refusal = None if public else self._refusal(scope["method"], headers)
        if refusal is not None:
            await refusal(scope, receive, send)
            return
        read = 0

        async def limited() -> dict:
            nonlocal read
            message = await receive()
            if message["type"] == "http.request":
                read += len(message.get("body", b""))
                if read > self.max_body:
                    raise HTTPException(413, "request body is too large")
            return message

        await self.app(scope, limited, send)

    def _refusal(self, method: str, headers: Headers) -> JSONResponse | None:
        if self.token is None and _host_name(headers.get("host", "")) not in self.hosts:
            # Without a token, only requests addressed to this machine's own names are served: a web page that
            # points its own domain name at 127.0.0.1 (DNS rebinding) would otherwise pass the origin check.
            return JSONResponse({"detail": "this host name is not allowed; set QWERTY_API_TOKEN to serve other "
                                           "names"}, 403)
        if self.token is not None:
            scheme, _, value = headers.get("authorization", "").partition(" ")
            if scheme.lower() != "bearer" or not hmac.compare_digest(value.encode(), self.token.encode()):
                return JSONResponse({"detail": "missing or wrong bearer token"}, 401,
                                    headers={"WWW-Authenticate": "Bearer"})
        # A browser lets any web page post a form to a local server; only the server's own pages may.
        origin = headers.get("origin")
        if origin is not None and method not in ("GET", "HEAD", "OPTIONS"):
            if urlsplit(origin).netloc != headers.get("host"):
                return JSONResponse({"detail": "cross-origin requests are not allowed"}, 403)
        length = headers.get("content-length", "")
        if length.isdigit() and int(length) > self.max_body:
            return JSONResponse({"detail": "request body is too large"}, 413)
        return None


def _host_name(host: str) -> str:
    try:
        return (urlsplit("//" + host).hostname or "").lower()
    except ValueError:
        return ""


class _SecurityHeaders:
    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> None:
        async def with_headers(message: dict) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in SECURITY_HEADERS.items():
                    headers[name] = value
                path = scope.get("path", "")
                if path == "/" or path.startswith("/static/"):
                    # The page and its scripts are checked on every visit, so an update shows at once
                    # (the file's ETag makes an unchanged file a cheap 304).
                    headers["Cache-Control"] = "no-cache"
            await send(message)

        await self.app(scope, receive, with_headers if scope["type"] == "http" else send)


# ---------------------------------------------------------------- jobs


class _Jobs:
    """FIFO queue, one worker thread, one JSON file per job under `runs_dir`/jobs."""

    def __init__(self, runs_dir: Path, runner: Callable, keep_uploads: bool) -> None:
        self.dir = runs_dir / "jobs"
        self.uploads = runs_dir / "uploads"
        self.runner = runner
        self.keep_uploads = keep_uploads
        self._jobs: OrderedDict[str, dict] = OrderedDict()
        self._lock = threading.Lock()
        self._queue: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self.uploads.mkdir(parents=True, exist_ok=True)
        for path in self.dir.glob("*.json"):
            record = self._read(path)
            if record is not None and record.get("status") in ("queued", "running"):
                record.update(status="failed", error="server restarted")
                self._write(record)
        self._queue = queue.Queue()
        self._thread = threading.Thread(target=self._work, args=(self._queue,), daemon=True, name="qwerty-jobs")
        self._thread.start()

    def stop(self) -> None:
        self._queue.put(None)
        if self._thread is not None:
            self._thread.join(timeout=5)

    def queued(self) -> int:
        with self._lock:
            return sum(1 for r in self._jobs.values() if r["status"] == "queued")

    def add(self, job_id: str, request: SearchRequest, cfg: SearchConfig) -> None:
        record = {"job_id": job_id, "status": "queued", "progress": {"frames": 0}, "error": None,
                  "run_dir": None, "incidents": []}
        with self._lock:
            self._jobs[job_id] = record
            self._write(record)
            self._trim()
        self._queue.put((job_id, request, cfg))

    def get(self, job_id: str) -> dict | None:
        if not _JOB_ID.fullmatch(job_id):
            return None
        with self._lock:
            record = self._jobs.get(job_id)
            if record is not None:
                return {**record, "progress": dict(record["progress"])}
            return self._read(self.dir / f"{job_id}.json")

    # ------------------------------------------------------------ internals

    @staticmethod
    def _read(path: Path) -> dict | None:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return record if isinstance(record, dict) and "job_id" in record else None

    def _write(self, record: dict) -> None:
        path = self.dir / f"{record['job_id']}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record), encoding="utf-8")
        os.replace(tmp, path)

    def _update(self, job_id: str, **changes: Any) -> None:
        with self._lock:
            record = self._jobs.get(job_id) or self._read(self.dir / f"{job_id}.json")
            if record is None:
                return
            record.update(changes)
            self._write(record)
            self._trim()

    def _progress(self, job_id: str, frames: int) -> None:
        # Memory only: this is called from inside the frame loop.
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id]["progress"] = {"frames": int(frames)}

    def _trim(self) -> None:
        finished = [k for k, v in self._jobs.items() if v["status"] in ("done", "failed")]
        for job_id in finished[:max(0, len(self._jobs) - MAX_JOBS_IN_MEMORY)]:
            del self._jobs[job_id]

    def _work(self, jobs: queue.Queue) -> None:
        while (item := jobs.get()) is not None:
            job_id, request, cfg = item
            self._update(job_id, status="running")
            try:
                result = self.runner(request, cfg, progress=lambda frames, total: self._progress(job_id, frames))
                outcome = {"status": "done", "run_dir": str(Path(result.run_dir).resolve()),
                           "incidents": [i.model_dump(mode="json") for i in result.incidents],
                           "warnings": run_warnings(result.summary or {}, result.incidents)}
            except MissingZoneError as exc:
                message = f"the prompt needs a zone ('{exc.zone}'); {ZONE_FORMAT}"
                log.error("job %s failed: %s", job_id, message)
                outcome = {"status": "failed", "error": message}
            except BaseException as exc:  # noqa: BLE001 - the worker must outlive any job
                message = mask_url(f"{type(exc).__name__}: {exc}")
                log.error("job %s failed: %s", job_id, message)
                outcome = {"status": "failed", "error": message}
            if not self.keep_uploads:
                shutil.rmtree(self.uploads / job_id, ignore_errors=True)
            try:
                self._update(job_id, **outcome)
            except OSError:
                log.exception("could not save job %s", job_id)


# ---------------------------------------------------------------- validation


def _invalid(detail: str) -> HTTPException:
    return HTTPException(422, detail)


def _parse_zones(text: str | None) -> dict[str, list[tuple[float, float]]]:
    if not text or not text.strip():
        return {}
    try:
        raw = json.loads(text)
    except ValueError:
        raise _invalid(ZONE_FORMAT) from None
    if not isinstance(raw, dict):
        raise _invalid(ZONE_FORMAT)
    zones: dict[str, list[tuple[float, float]]] = {}
    for name, points in raw.items():
        if not name.strip() or not isinstance(points, list) or len(points) < 3:
            raise _invalid(f"zone {name!r} needs at least 3 points; {ZONE_FORMAT}")
        for point in points:
            if not (isinstance(point, list) and len(point) == 2
                    and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                            and 0 <= v <= 1 for v in point)):
                raise _invalid(f"zone {name!r} has a bad point; {ZONE_FORMAT}")
        zones[name.strip()] = [(float(x), float(y)) for x, y in points]
    return zones


def _require_public_url(url: str) -> None:
    """Refuse anything but a stream or web URL whose host resolves only to public addresses."""
    refused = _invalid("video_url must be an rtsp, rtsps, http or https URL of a public host")
    if any(c.isspace() or not c.isprintable() or c == "\\" for c in url):
        raise refused
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port
        if parts.scheme.lower() not in URL_SCHEMES or not host:
            raise refused
        found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        addresses = [ipaddress.ip_address(info[4][0].split("%")[0]) for info in found]
    except (OSError, ValueError):  # ValueError covers bad ports and bad host names
        raise refused from None
    for address in addresses:
        address = getattr(address, "ipv4_mapped", None) or address
        if not address.is_global or address.is_multicast:
            raise refused
    if not addresses:
        raise refused


def _save_upload(upload: UploadFile, folder: Path, stem: str, suffixes: tuple[str, ...], limit: int) -> Path:
    """Copy an upload to `folder`; the client's file name only picks the extension, from `suffixes`."""
    suffix = Path(upload.filename or "").suffix.lower()
    path = folder / (stem + (suffix if suffix in suffixes else suffixes[0]))
    size = 0
    with path.open("wb") as out:
        while chunk := upload.file.read(CHUNK_BYTES):
            size += len(chunk)
            if size > limit:
                raise HTTPException(413, f"upload is larger than {limit // CHUNK_BYTES} MB")
            out.write(chunk)
    if size == 0:
        raise _invalid(f"the {stem} upload is empty")
    return path


def _is_video_container(path: Path) -> bool:
    """True for MP4/MOV, AVI and Matroska/WebM files. The decoder picks the format from the content, so a text
    playlist renamed to .mp4 would otherwise be opened as one and read files from the server's disk."""
    with path.open("rb") as f:
        head = f.read(12)
    return (head[4:8] in ISO_BOX_TYPES or (head[:4] == b"RIFF" and head[8:12] == b"AVI ")
            or head[:4] == MATROSKA_MAGIC)


# ---------------------------------------------------------------- app


def create_app(runner: Callable = run_search, cfg_factory: Callable[[], SearchConfig] = SearchConfig,
               runs_dir: Path = Path("runs"), token: str | None = _ENV_TOKEN, max_upload_mb: int = 2048,
               allow_url: bool = False, keep_uploads: bool = False,
               allowed_hosts: Sequence[str] = ()) -> FastAPI:
    if token is _ENV_TOKEN:
        token = os.environ.get("QWERTY_API_TOKEN")
    token = token or None
    runs_dir = Path(runs_dir)
    max_bytes = max_upload_mb * 1024 * 1024
    jobs = _Jobs(runs_dir, runner, keep_uploads)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        jobs.start()
        try:
            yield
        finally:
            jobs.stop()

    # The interactive docs load scripts from a CDN, which the content policy forbids.
    api = FastAPI(title="QWERTY video search", lifespan=lifespan, docs_url=None, redoc_url=None)
    api.state.jobs = jobs
    api.add_middleware(_Guard, token=token, max_body=max_bytes + BODY_OVERHEAD_BYTES,
                       hosts=LOOPBACK_HOSTS + tuple(allowed_hosts))
    api.add_middleware(_SecurityHeaders)  # added last, so it wraps the guard's refusals too
    api.mount("/static", StaticFiles(directory=STATIC_DIR, check_dir=False), name="static")

    @api.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    def job_or_404(job_id: str) -> dict:
        record = jobs.get(job_id)
        if record is None:
            raise HTTPException(404, "no such job")
        return record

    def finished_or_409(job_id: str) -> dict:
        record = job_or_404(job_id)
        if record["status"] != "done":
            raise HTTPException(409, f"job is {record['status']}")
        return record

    @api.post("/jobs", status_code=202)
    def create_job(video: Annotated[UploadFile | None, File()] = None,
                   video_url: Annotated[str | None, Form()] = None,
                   prompt: Annotated[str | None, Form()] = None,
                   ref_image: Annotated[UploadFile | None, File()] = None,
                   ref_hint: Annotated[str | None, Form()] = None,
                   zones: Annotated[str | None, Form()] = None,
                   preset: Annotated[str, Form()] = "balanced",
                   camera: Annotated[str | None, Form()] = None,
                   keep_rejected: Annotated[bool, Form()] = False) -> dict:
        if jobs.queued() >= MAX_QUEUED_JOBS:
            raise HTTPException(429, f"the job queue is full ({MAX_QUEUED_JOBS} waiting); try again later")
        prompt = (prompt or "").strip() or None
        if (video is None) == (not video_url):
            raise _invalid("send exactly one of video (a file) or video_url")
        if prompt is None and ref_image is None:
            raise _invalid("send a prompt, a ref_image, or both")
        if preset not in PRESETS:
            raise _invalid(f"preset must be one of {', '.join(PRESETS)}")
        if camera and camera not in CAMERAS:
            raise _invalid(f"camera must be one of {', '.join(CAMERAS)}")
        polygons = _parse_zones(zones)
        if prompt is not None:
            try:
                keyword_plan(prompt, zones=list(polygons))
            except MissingZoneError as exc:
                raise _invalid(f"the prompt needs a zone ('{exc.zone}'); {ZONE_FORMAT}") from None
        cfg = apply_preset(cfg_factory(), preset)
        cfg.out_dir = str(runs_dir)
        if camera:
            cfg.fast.camera_mode = camera
        if keep_rejected:
            cfg.vlm.require_verification = False  # alarms the VLM rejects stay in the results, marked unverified
        if video_url:
            if not allow_url:
                raise _invalid("video_url is disabled on this server; upload the file instead")
            _require_public_url(video_url)
            if cfg.offline_only:
                raise _invalid(f"preset {preset} is for uploaded files only")

        job_id = uuid.uuid4().hex
        folder = jobs.uploads / job_id
        folder.mkdir(parents=True)
        try:
            if video_url:
                source = video_url
            else:
                saved = _save_upload(video, folder, "video", VIDEO_SUFFIXES, max_bytes)
                if not _is_video_container(saved):
                    raise _invalid("the video upload is not a supported video file (MP4, MOV, AVI, MKV or WebM)")
                source = str(saved)
            ref_path = None
            if ref_image is not None:
                ref_path = str(_save_upload(ref_image, folder, "ref", IMAGE_SUFFIXES,
                                            min(max_bytes, MAX_REF_IMAGE_MB * 1024 * 1024)))
            request = SearchRequest(video=source, prompt=prompt, ref_image=ref_path, ref_hint=ref_hint or None,
                                    zones=polygons, max_frames=URL_MAX_FRAMES if video_url else None)
            jobs.add(job_id, request, cfg)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return {"job_id": job_id}

    @api.get("/jobs/{job_id}")
    def job_status(job_id: str) -> dict:
        record = job_or_404(job_id)
        return {**{k: record[k] for k in ("status", "progress", "error")}, "warnings": record.get("warnings", [])}

    @api.get("/jobs/{job_id}/incidents")
    def job_incidents(job_id: str) -> list[dict]:
        return finished_or_409(job_id)["incidents"]

    @api.get("/jobs/{job_id}/files/{name:path}")
    def job_file(job_id: str, name: str) -> FileResponse:
        record = finished_or_409(job_id)
        refused = HTTPException(400, "bad file name")
        if "\\" in name or ":" in name or "\0" in name or name.startswith("/") or not record["run_dir"]:
            raise refused
        root = Path(record["run_dir"]).resolve()
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise refused
        if not path.is_file():
            raise HTTPException(404, "no such file")
        return FileResponse(path)

    return api


app = create_app()
