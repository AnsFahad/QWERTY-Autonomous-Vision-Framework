"""Search a video for incidents described by a prompt and/or a reference photo.

Example:
    python scripts/qwerty_search.py --video assets/realtime.mp4 --prompt "car collision" --local-only

Exit codes: 0 ok; 2 bad arguments or a prompt that needs a zone that was not
given; 3 unreadable video; 130 interrupted (reports are still written).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qwerty.compiler import MissingZoneError  # noqa: E402
from qwerty.config import SearchConfig, apply_preset  # noqa: E402
from qwerty.incidents import print_incidents  # noqa: E402
from qwerty.orchestrator import SearchRequest, run_search, run_warnings  # noqa: E402
from qwerty.video_source import VideoOpenError  # noqa: E402

ZONE_SYNTAX = "--zone NAME=x,y;x,y;x,y"


class _Parser(argparse.ArgumentParser):
    def error(self, message: str):  # exit code 2 with the message on stderr, as argparse does
        self.print_usage(sys.stderr)
        raise SystemExit(f"{self.prog}: error: {message}")


def _zone(text: str) -> tuple[str, list[tuple[float, float]]]:
    name, sep, pts = text.partition("=")
    name = name.strip()
    if not sep or not name:
        raise argparse.ArgumentTypeError(f"zone must look like {ZONE_SYNTAX[7:]} (got {text!r})")
    points = []
    for chunk in pts.split(";"):
        xy = chunk.split(",")
        if len(xy) != 2:
            raise argparse.ArgumentTypeError(f"zone {name!r}: each point is x,y (got {chunk!r})")
        try:
            x, y = float(xy[0]), float(xy[1])
        except ValueError:
            raise argparse.ArgumentTypeError(f"zone {name!r}: coordinates must be numbers") from None
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise argparse.ArgumentTypeError(f"zone {name!r}: coordinates are normalised 0-1 (got {x},{y})")
        points.append((x, y))
    if len(points) < 3:
        raise argparse.ArgumentTypeError(f"zone {name!r}: needs at least 3 points")
    return name, points


def _positive(kind):
    def parse(text: str):
        v = kind(text)
        if v <= 0:
            raise argparse.ArgumentTypeError(f"must be > 0 (got {text})")
        return v
    return parse


def _non_negative(text: str) -> float:
    v = float(text)
    if v < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0 (got {text})")
    return v


def _unit(text: str) -> float:
    v = float(text)
    if not 0.0 <= v <= 1.0:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1 (got {text})")
    return v


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = _Parser(prog="qwerty_search", description="Find incidents in a video from a prompt and/or a photo.")
    p.add_argument("--video", required=True, help="file path, camera index, or rtsp:// / http(s):// URL")
    p.add_argument("--prompt", help="what to look for, in plain words")
    p.add_argument("--ref-image", help="reference photo of the object or person to find")
    p.add_argument("--ref-hint", help="short text describing the reference photo")
    p.add_argument("--zone", action="append", type=_zone, default=[], metavar="NAME=x,y;x,y;x,y",
                   help="named polygon in normalised 0-1 coordinates (repeatable)")
    p.add_argument("--camera", choices=["dashcam", "cctv"])
    p.add_argument("--preset", choices=["fast", "balanced", "max"], default="balanced")
    p.add_argument("--tracker", choices=["bytetrack", "historical_iou"])
    p.add_argument("--process-fps", type=_positive(float))
    p.add_argument("--sim-threshold", type=_unit)
    p.add_argument("--budget-usd", type=_non_negative)
    p.add_argument("--model", help="VLM model id")
    p.add_argument("--scan-model", help="VLM model id for semantic scans")
    p.add_argument("--fallback-model", help="VLM model id to ask once when the first is out of quota or down")
    p.add_argument("--local-only", action="store_true", help="never call the VLM")
    p.add_argument("--no-verify", action="store_true", help="keep candidates the VLM rejects")
    p.add_argument("--allow-slow", action="store_true", help="allow the max preset on a live source")
    p.add_argument("--device", choices=["cuda", "cpu"])
    p.add_argument("--max-frames", type=_positive(int))
    p.add_argument("--save-video", help="write an annotated video here")
    p.add_argument("--display", action="store_true", help="show the annotated video")
    p.add_argument("--out", help="output folder (default: runs)")
    ns = p.parse_args(argv)
    names = [n for n, _ in ns.zone]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        p.error(f"zone names must be unique: {', '.join(dupes)}")
    if not ns.prompt and not ns.ref_image:
        p.error("at least one of --prompt / --ref-image is required")
    return ns


def build_request_and_config(ns: argparse.Namespace) -> tuple[SearchRequest, SearchConfig]:
    cfg = apply_preset(SearchConfig(), ns.preset)
    if ns.camera:
        cfg.fast.camera_mode = ns.camera
    if ns.tracker:
        cfg.fast.tracker = ns.tracker
    if ns.process_fps:
        cfg.process_fps = ns.process_fps
    if ns.sim_threshold is not None:
        cfg.matcher.sim_threshold = ns.sim_threshold
    if ns.budget_usd is not None:
        cfg.vlm.budget_usd = ns.budget_usd
    if ns.model:
        cfg.vlm.model = ns.model
    if ns.scan_model:
        cfg.vlm.scan_model = ns.scan_model
    if ns.fallback_model:
        cfg.vlm.fallback_model = ns.fallback_model
    if ns.local_only:
        cfg.vlm.local_only = True
    if ns.no_verify:
        cfg.vlm.require_verification = False
    if ns.device:
        cfg.base.yolo.device = ns.device
    if ns.out:
        cfg.out_dir = ns.out
    video: str | int = int(ns.video) if ns.video.isdigit() else ns.video
    req = SearchRequest(video=video, prompt=ns.prompt, ref_image=ns.ref_image, ref_hint=ns.ref_hint,
                        zones=dict(ns.zone), max_frames=ns.max_frames, save_video=ns.save_video,
                        display=ns.display, allow_slow=ns.allow_slow)
    return req, cfg


def main(argv: list[str] | None = None) -> int:
    try:
        ns = parse_args(sys.argv[1:] if argv is None else argv)
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
            return 2
        return int(e.code or 0)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    req, cfg = build_request_and_config(ns)
    try:
        res = run_search(req, cfg)
    except MissingZoneError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except VideoOpenError as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    except ValueError as e:
        msg = str(e)
        if "offline-only" in msg:
            msg += " (use --allow-slow)"
        print(f"error: {msg}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted: partial reports were written", file=sys.stderr)
        return 130
    plan = res.plan
    source = plan.source + (f" (fallback reason: {plan.source_reason})" if plan.source != "llm" else "")
    print(f"plan: {source}; classes: {', '.join(plan.yolo_classes)}")
    print_incidents(res.incidents)
    s = res.summary
    print(f"frames: {s['frames']}  avg fps: {s['avg_fps']}  VLM spend: ${s['spent_usd']:.4f}")
    for warning in run_warnings(s, res.incidents):
        print(f"warning: {warning}", file=sys.stderr)
    print(f"run folder: {res.run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
