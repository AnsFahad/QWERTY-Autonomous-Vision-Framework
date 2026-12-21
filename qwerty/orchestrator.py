"""One search run: video + prompt and/or reference photo -> incidents and reports.

The per-frame loop runs perception, the fast rules (Mode A), the photo
matcher (Mode B) and feeds the semantic worker (Mode C). A dashcam collision
search uses the crash model in place of the collision rule once the model is
installed (see qwerty/crash_lane.py). VLM calls happen
only on worker threads; the loop just enqueues work and collects finished
results. Whatever happens (end of video, error, Ctrl+C), the ``finally``
block drains the worker and writes every report.
"""

from __future__ import annotations

import json
import logging
import math
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from qwerty.compiler import asks_for_count, compile_prompt, keyword_plan
from qwerty.config import SearchConfig
from qwerty.crash_lane import CrashLane
from qwerty.fast_path import Candidate, EpisodeUpdate, FastPath
from qwerty.incidents import IncidentLog
from qwerty.schemas import DetectionPlan, Incident
from qwerty.semantic_jobs import Job, map_result
from qwerty.semantic_worker import SemanticWorker
from qwerty.timing import StageTimer
from qwerty.video_source import LIVE_PREFIXES, VideoSource
from qwerty.vlm_client import LANES, VLMResult

__all__ = ["SearchRequest", "SearchResult", "run_search", "run_warnings"]

log = logging.getLogger("qwerty.orchestrator")

LIVE_DRAIN_SEC = 5.0
PROGRESS_EVERY = 10
INTERNAL_ERRORS = {"drain_timeout", "verify_queue_full", "not_requested", "local_only", "unavailable"}


@dataclass
class SearchRequest:
    video: str | int
    prompt: str | None = None
    ref_image: str | None = None
    ref_hint: str | None = None
    zones: dict[str, list[tuple[float, float]]] = field(default_factory=dict)
    max_frames: int | None = None
    save_video: str | None = None
    display: bool = False
    allow_slow: bool = False


@dataclass
class SearchResult:
    run_dir: Path
    plan: DetectionPlan | None
    incidents: list[Incident]
    summary: dict


def _is_live(video: str | int) -> bool:
    return isinstance(video, int) or str(video).lower().startswith(LIVE_PREFIXES)


def _new_run_dir(out_dir: str) -> Path:
    base = Path(out_dir) / time.strftime("%Y%m%d-%H%M%S")
    d, n = base, 1
    while d.exists():
        n += 1
        d = base.with_name(f"{base.name}-{n}")
    d.mkdir(parents=True)
    return d


def _with_classes(plan: DetectionPlan, classes: list[str]) -> DetectionPlan:
    merged = list(dict.fromkeys([*plan.yolo_classes, *[c.strip().lower() for c in classes if c.strip()]]))[:20]
    return DetectionPlan(**{**plan.model_dump(), "yolo_classes": merged})


def _unverified(c: Candidate, plan: DetectionPlan, error: str):
    job = Job("verify_match" if c.mode == "visual_match" else "verify_rule", None, list(c.strip), "", c, None)
    return map_result(job, VLMResult(None, error, None, None, 0, 0, 0.0, 0.0), plan, True)


def _crash_model(cfg: SearchConfig, plan: DetectionPlan, model) -> tuple[object | None, str]:
    """The crash model to use for this run, or None with the reason (the collision rule then runs as before)."""
    if cfg.fast.camera_mode != "dashcam" or not any(r.type == "collision_ttc" for r in plan.fast_rules):
        return None, "not_requested"
    if not cfg.crash.enabled:
        return None, "disabled"
    if model is None:
        from qwerty.models.crash_model import CrashModel, crash_model_status
        status = crash_model_status(cfg.crash.weights)
        if status is not None:
            return None, status
        model = CrashModel(cfg.crash.weights, device=cfg.base.yolo.device, half=cfg.crash.half)
    try:
        model.load()
    except Exception as e:  # a model that cannot load must not stop the search
        log.warning("crash model could not load; using the collision rule: %s", e)
        return None, f"failed: {type(e).__name__}: {e}"
    return model, "on"


def run_search(request: SearchRequest, cfg: SearchConfig, vlm=None, perception=None, embedder=None,
               on_incident: Callable[[Incident], None] | None = None,
               progress: Callable[[int, int | None], None] | None = None, crash_model=None) -> SearchResult:
    # 1. validate and open the source
    if not (request.prompt and request.prompt.strip()) and not request.ref_image:
        raise ValueError("a prompt or a reference image (ref_image) is required")
    if cfg.offline_only and _is_live(request.video) and not request.allow_slow:
        raise ValueError("this preset is offline-only; pass allow_slow to run it on a live source")
    source = VideoSource(request.video, process_fps=cfg.process_fps)
    handler: logging.Handler | None = None
    try:
        run_dir = _new_run_dir(cfg.out_dir)
        handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logging.getLogger("qwerty").addHandler(handler)
        logging.getLogger("qwerty").setLevel(logging.INFO)

        # 2. VLM client
        local_only = cfg.vlm.local_only
        if vlm is None and not local_only:
            from qwerty.vlm_client import VLMClient
            vlm = VLMClient(cfg.vlm, call_log=run_dir / "vlm_calls.jsonl")
        active_vlm = None if local_only else vlm
        vlm_available = active_vlm is not None and bool(getattr(active_vlm, "available", False))

        # 3. plan
        reference = classes = None
        if request.ref_image:
            from qwerty.visual_matcher import classify_reference, load_reference_image
            reference = load_reference_image(request.ref_image)
            if embedder is None:
                from qwerty.visual_matcher import ImageEmbedder
                m = cfg.matcher
                embedder = ImageEmbedder(m.clip_model, m.clip_pretrained, cfg.base.yolo.device, m.precision,
                                         cpu_below_free_vram_gb=_clip_cpu_threshold_gb(cfg, perception is None))
            classes = classify_reference(reference, embedder, active_vlm)
        if request.prompt and request.prompt.strip():
            plan = compile_prompt(request.prompt, active_vlm, cfg.vlm, zones=list(request.zones))
        else:
            plan = keyword_plan(request.ref_hint or " ".join(classes or []), zones=list(request.zones))
            # A photo-only search reports photo matches, not every object of the photo's class.
            plan = plan.model_copy(update={"fast_rules": [], "needs_semantic_scan": False})
        if classes:
            plan = _with_classes(plan, classes)
        (run_dir / "plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
        log.info("plan source=%s reason=%s classes=%s", plan.source, plan.source_reason, plan.yolo_classes)
    except BaseException:
        source.close()
        if handler is not None:
            logging.getLogger("qwerty").removeHandler(handler)
            handler.close()
        raise

    # 4. modes
    timer = StageTimer()
    candidates: list[Candidate] = []
    episodes: list[EpisodeUpdate] = []
    worker = None
    crash = None
    try:
        model, crash_status = _crash_model(cfg, plan, crash_model)
        fast_plan = plan
        if model is not None:
            fast_plan = plan.model_copy(update={"fast_rules": [r for r in plan.fast_rules if r.type != "collision_ttc"]})
            crash = CrashLane(cfg.crash, model, recorded=not source.is_live)
            crash.start()
        log.info("crash model: %s", crash_status)
        built_perception = perception is None
        if built_perception:
            from qwerty.perception import Perception
            perception = Perception(cfg, plan.yolo_classes)
            if cfg.fast.tracker == "bytetrack":
                from qwerty.tracking.stitcher import IdStitcher
                perception.stitcher = IdStitcher()
        fast = FastPath(cfg, fast_plan, request.zones, perception, candidates.append, episodes.append)
        fast.timer = timer
        fast.configure(source.width, source.height, source.process_fps)
        matcher = None
        if reference is not None:
            from qwerty.visual_matcher import VisualMatcher
            matcher = VisualMatcher(cfg.matcher, embedder, candidates.append, episodes.append, vlm_available)
            matcher.set_reference(reference, request.ref_hint)
        worker = SemanticWorker(cfg, plan, active_vlm, reference=reference, recorded=not source.is_live)
        worker.no_vlm_error = "local_only" if local_only else "unavailable"
        worker.start()
        incident_log = IncidentLog(run_dir, cfg.merge_gap_sec,
                                   cfg.semantic.semantic_merge_factor * cfg.semantic.sample_interval_sec)
    except BaseException:
        if worker is not None:
            worker.stop()
        if crash is not None:
            crash.stop()
        source.close()
        logging.getLogger("qwerty").removeHandler(handler)
        handler.close()
        raise

    state = {"last_error": None}
    est_total = None
    if source.total_frames:
        est_total = math.ceil(source.total_frames / source.stride)
    if request.max_frames:
        est_total = min(est_total, request.max_frames) if est_total else request.max_frames

    def route() -> None:
        if crash is not None:
            new, ups = crash.poll()
            candidates.extend(new)
            episodes.extend(ups)
        while candidates:
            c = candidates.pop(0)
            if c.mode == "visual_match" and not (c.needs_vlm or cfg.matcher.verify_matches):
                _add(_unverified(c, plan, "not_requested"))
            else:
                worker.submit_candidate(c)
        for r in worker.poll_results():
            if r.error and r.error.split(":")[0] not in INTERNAL_ERRORS:
                state["last_error"] = r.error
            _add(r)
        while episodes:
            incident_log.on_episode(episodes.pop(0))

    def _add(r) -> None:
        if r is None:
            return
        inc = incident_log.add(r)
        if inc is not None and on_incident is not None:
            on_incident(inc)

    writer = None
    frames, first_t, last_tf = 0, None, None
    interrupted = False
    wall0 = time.perf_counter()
    try:
        # 5. per-frame loop
        it = iter(source)
        while True:
            if request.max_frames and frames >= request.max_frames:
                break
            with timer.stage("read"):
                tf = next(it, None)
            if tf is None:
                break
            first_t = tf.t_sec if first_t is None else first_t
            tracks = fast.step(tf)
            if matcher is not None:
                with timer.stage("matcher"):
                    matcher.update(tf, tracks)
            if crash is not None:
                with timer.stage("crash"):
                    crash.observe(tf)
            with timer.stage("semantic"):
                worker.observe(tf, tracks)
            with timer.stage("results"):
                route()
            last_tf = tf
            frames += 1
            if progress is not None and frames % PROGRESS_EVERY == 0:
                progress(frames, est_total)
            if request.save_video or request.display:
                img = _annotate(tf.frame, tracks)
                if request.save_video:
                    if writer is None:
                        writer = AnnotatedVideo(request.save_video, source.process_fps)
                    writer.put(img, tf.t_sec)
                if request.display:
                    cv2.imshow("QWERTY", img)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    except KeyboardInterrupt:
        interrupted = True
        raise
    finally:
        # 6. drain and report, whatever happened
        try:
            if last_tf is not None:
                fast.flush(last_tf)
                if matcher is not None:
                    matcher.close_all(last_tf)
            if crash is not None:
                new, ups = crash.finish(LIVE_DRAIN_SEC if source.is_live else cfg.semantic.drain_timeout_sec)
                candidates.extend(new)
                episodes.extend(ups)
            route()
            worker.drain(LIVE_DRAIN_SEC if source.is_live else worker.drain_budget())
            route()
        finally:
            worker.stop()
            if crash is not None:
                crash.stop()
            source.close()
            if writer is not None:
                writer.close()
            if request.display:
                try:
                    cv2.destroyAllWindows()
                except cv2.error:
                    pass
        try:
            incidents = incident_log.finalise()
            elapsed = max(1e-9, time.perf_counter() - wall0)
            summary = _summary(frames, first_t, last_tf, source, timer, active_vlm, worker, plan, state, interrupted,
                               elapsed)
            summary["crash_model"] = {"status": crash_status, **(crash.stats if crash is not None else {})}
            incident_log.write_reports(summary)
            summary.update(incidents=len(incidents), rejected=incident_log.rejected)
            if progress is not None:
                progress(frames, est_total)
            if interrupted:
                incident_log.print_report()
            log.info("run finished: frames=%d incidents=%d interrupted=%s", frames, len(incidents), interrupted)
        finally:
            logging.getLogger("qwerty").removeHandler(handler)
            handler.close()
    return SearchResult(run_dir, plan, incidents, summary)


UNVERIFIED_PREFIX = "not verified: "
# Unverified on purpose: the user asked for no VLM, or for no verification.
UNVERIFIED_BY_CHOICE = {"local_only", "not_requested"}
UNVERIFIED_TEXT = {"verify_queue_full": "the VLM was too busy",
                   "drain_timeout": "the run ended before the VLM answered"}


NO_VLM_KEY = "unavailable:no_credentials"


def run_warnings(summary: dict, incidents=()) -> list[str]:
    """Plain-language notes on everything that silently made a run weaker than asked."""
    out = []
    reason = summary.get("plan_source_reason") or ""
    no_key = reason == NO_VLM_KEY
    if no_key:
        # One note instead of a warning per failed call: nothing was asked of the VLM at all.
        out.append("No VLM key was found, so only the local checks ran and every result is unverified.")
    elif summary.get("plan_source") == "keyword_fallback" and reason and reason != "local_only":
        out.append(f"The VLM could not read the prompt ({reason}), so a simpler keyword plan was used.")
    unchecked = summary.get("failed_scans", 0) + summary.get("dropped_scans", 0)
    if unchecked and not no_key:
        out.append(f"{unchecked} of {summary.get('scans', 0)} scans got no answer, "
                   "so part of the video was not checked.")
    # Each incident carries the reason it was not verified; the run's last error may be about another call.
    causes: dict[str, int] = {}
    for inc in incidents:
        if inc.verdict.verification_status == "vlm_verified":
            continue
        text = inc.verdict.reasoning or ""
        error = text[len(UNVERIFIED_PREFIX):] if text.startswith(UNVERIFIED_PREFIX) else ""
        if not error or error.split(":")[0] in UNVERIFIED_BY_CHOICE or (no_key and error == NO_VLM_KEY):
            continue
        cause = UNVERIFIED_TEXT.get(error, error)
        causes[cause] = causes.get(cause, 0) + 1
    for cause, n in causes.items():
        noun = "incident" if n == 1 else "incidents"
        out.append(f"{n} {noun} could not be checked by the VLM ({cause}).")
    if asks_for_count(summary.get("prompt") or ""):
        out.append("This search lists moments and does not count: each row is one tracked object or event, "
                   "so the number of rows is not a reliable total.")
    out += _crash_warnings(summary.get("crash_model") or {})
    return out


def _crash_warnings(crash: dict) -> list[str]:
    status = crash.get("status") or "not_requested"
    rule = "so the simpler collision rule was used; it raises many false alarms on dashcam video."
    if status == "not_installed":
        return [f"The dashcam crash model is not installed, {rule} "
                "Run scripts/fetch_crash_model.py to install it."]
    if status == "missing_dependency":
        return [f"The dashcam crash model needs extra packages (pip install -r requirements-crash.txt), {rule}"]
    if status.startswith("failed"):
        return [f"The dashcam crash model could not run ({status[len('failed: '):]}), {rule}"]
    out = []
    if crash.get("error"):
        out.append(f"The dashcam crash model stopped ({crash['error']}), so the rest of the video "
                   "was not checked for crashes.")
    if crash.get("windows_dropped"):
        out.append(f"{crash['windows_dropped']} crash-model windows were skipped because the model fell behind "
                   "the live video.")
    return out


def _summary(frames, first_t, last_tf, source, timer, vlm, worker, plan, state, interrupted, elapsed) -> dict:
    stats = vlm.stats() if vlm is not None else {"lanes": {}, "spent_usd": 0.0}
    lanes = stats.get("lanes", {})
    wstats = worker.stats()
    duration = (last_tf.t_sec - (first_t or 0.0)) if last_tf is not None else 0.0
    last_error = (getattr(vlm, "last_error", None) if vlm is not None else None) or state["last_error"]
    return {
        "frames": frames, "duration_sec": round(duration, 3), "src_fps": source.src_fps,
        "process_fps": source.process_fps, "stride": source.stride, "avg_fps": round(frames / elapsed, 2),
        "stage_ms": timer.summary(), "live_drops": source.drops,
        "vlm_calls_by_lane": {lane: lanes.get(lane, {}).get("calls", 0) for lane in LANES},
        "spent_by_lane": {lane: lanes.get(lane, {}).get("spent_usd", 0.0) for lane in LANES},
        "spent_usd": stats.get("spent_usd", 0.0), "vlm_last_error": last_error,
        "scans": wstats["scans"] + wstats["dropped_scans"], "failed_scans": wstats["failed_scans"],
        "dropped_scans": wstats["dropped_scans"], "overflow_unverified": wstats["overflow_unverified"],
        "drain_unverified": wstats["drain_unverified"],
        "plan_source": plan.source, "plan_source_reason": plan.source_reason, "interrupted": interrupted,
        "prompt": plan.prompt,
    }


class AnnotatedVideo:
    """Writes the annotated video on its own thread; the frame loop only enqueues.

    Frames are placed by their timestamps at a fixed rate, so a live run that processes fewer frames than its
    nominal rate still plays back in real time: gaps repeat the previous frame, and frames that share a slot keep
    the newest.
    """

    QUEUE_FRAMES = 120

    def __init__(self, path: str, fps: float) -> None:
        self.path, self.fps = path, float(fps)
        self.dropped = 0
        self._queue: queue.Queue = queue.Queue(maxsize=self.QUEUE_FRAMES)
        self._thread = threading.Thread(target=self._run, name="qwerty-video-writer", daemon=True)
        self._thread.start()

    def put(self, img: np.ndarray, t_sec: float) -> None:
        try:
            self._queue.put_nowait((img, t_sec))
        except queue.Full:
            self.dropped += 1

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join()
        if self.dropped:
            log.warning("annotated video: %d frames dropped because writing fell behind", self.dropped)

    def _run(self) -> None:
        writer = last = None
        written, t0 = 0, None
        try:
            while (item := self._queue.get()) is not None:
                img, t = item
                if writer is None:
                    writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps,
                                             (img.shape[1], img.shape[0]))
                    t0 = t
                slot = round((t - t0) * self.fps)
                while last is not None and written < slot:
                    writer.write(last)
                    written += 1
                last = img
            if last is not None:
                writer.write(last)
        except Exception:  # noqa: BLE001 - a failed recording must not stop the search
            log.exception("could not write the annotated video")
        finally:
            if writer is not None:
                writer.release()


def _clip_cpu_threshold_gb(cfg: SearchConfig, detector_pending: bool) -> float:
    """Free VRAM below which CLIP runs on the CPU; it loads first, so leave room for the detector."""
    return cfg.matcher.cpu_below_free_vram_gb + (cfg.fast.vram_gb if detector_pending else 0.0)


def _annotate(frame: np.ndarray, tracks: list[dict]) -> np.ndarray:
    img = frame.copy()
    for tr in tracks:
        x1, y1, x2, y2 = (int(v) for v in tr["bbox"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 255), 2)
        cv2.putText(img, f"{tr.get('class_name', '')} {tr.get('id', '')}", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1, cv2.LINE_AA)
    return img
