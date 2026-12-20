"""qwerty_search command line: argument parsing, config building, exit codes."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location("qwerty_search", Path("scripts/qwerty_search.py"))
cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cli)


def clip(tmp_path, n=20):
    path = tmp_path / "clip.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (160, 120))
    for _ in range(n):
        w.write(np.zeros((120, 160, 3), np.uint8))
    w.release()
    return str(path)


def build(*argv):
    return cli.build_request_and_config(cli.parse_args(list(argv)))


def test_zone_parsing():
    req, _ = build("--video", "v.mp4", "--prompt", "p", "--zone", "dock=0.1,0.5;0.4,0.5;0.4,0.9",
                   "--zone", "gate=0,0;1,0;1,1")
    assert req.zones == {"dock": [(0.1, 0.5), (0.4, 0.5), (0.4, 0.9)], "gate": [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]}


@pytest.mark.parametrize("zone", ["dock=0.1,0.5;0.4,0.5", "dock", "=0.1,0.5;0.4,0.5;0.4,0.9",
                                  "dock=0.1,0.5;0.4,1.5;0.4,0.9", "dock=a,b;c,d;e,f", "dock=0.1;0.2;0.3"])
def test_bad_zone_exit_code_2(zone, capsys):
    assert cli.main(["--video", "v.mp4", "--prompt", "p", "--zone", zone]) == 2
    assert "zone" in capsys.readouterr().err.lower()


def test_duplicate_zone_name_exit_2(capsys):
    z = "dock=0.1,0.5;0.4,0.5;0.4,0.9"
    assert cli.main(["--video", "v.mp4", "--prompt", "p", "--zone", z, "--zone", z]) == 2


def test_zone_prompt_without_zone_exit_2_shows_syntax(tmp_path, capsys):
    code = cli.main(["--video", clip(tmp_path), "--prompt", "person entering the loading zone", "--local-only",
                     "--out", str(tmp_path / "runs")])
    assert code == 2 and "--zone NAME=x,y;x,y;x,y" in capsys.readouterr().err


def test_unreadable_video_exit_3(tmp_path, capsys):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"nope")
    assert cli.main(["--video", str(bad), "--prompt", "car", "--local-only", "--out", str(tmp_path)]) == 3
    assert "cannot" in capsys.readouterr().err.lower()


def test_preset_and_overrides():
    _, cfg = build("--video", "v.mp4", "--prompt", "p", "--preset", "max", "--sim-threshold", "0.8")
    assert cfg.fast.imgsz == 1280 and cfg.matcher.sim_threshold == 0.8 and cfg.offline_only
    _, cfg2 = build("--video", "v.mp4", "--prompt", "p", "--camera", "cctv", "--tracker", "historical_iou",
                    "--budget-usd", "0.5", "--model", "m-1", "--device", "cpu", "--no-verify", "--local-only",
                    "--out", "elsewhere")
    assert cfg2.fast.camera_mode == "cctv" and cfg2.fast.tracker == "historical_iou"
    assert cfg2.vlm.budget_usd == 0.5 and cfg2.vlm.model == "m-1" and cfg2.base.yolo.device == "cpu"
    assert cfg2.vlm.require_verification is False and cfg2.vlm.local_only and cfg2.out_dir == "elsewhere"
    _, default = build("--video", "v.mp4", "--prompt", "p")
    assert default.fast.imgsz == 640 and default.vlm.require_verification and not default.vlm.local_only


def test_process_fps_and_scan_model_flags():
    _, cfg = build("--video", "v.mp4", "--prompt", "p", "--process-fps", "12.5", "--scan-model", "s-1")
    assert cfg.process_fps == 12.5 and cfg.vlm.scan_model == "s-1"


@pytest.mark.parametrize("bad", [["--process-fps", "0"], ["--sim-threshold", "1.5"], ["--budget-usd", "-1"],
                                 ["--max-frames", "0"], ["--preset", "ultra"], ["--camera", "drone"]])
def test_bad_values_exit_2(bad):
    assert cli.main(["--video", "v.mp4", "--prompt", "p", *bad]) == 2


def test_max_preset_rejects_live_without_flag(capsys):
    assert cli.main(["--video", "rtsp://cam/stream", "--prompt", "p", "--preset", "max", "--local-only"]) == 2
    assert "allow-slow" in capsys.readouterr().err


def test_needs_prompt_or_photo(capsys):
    assert cli.main(["--video", "v.mp4"]) == 2
    assert "--prompt" in capsys.readouterr().err


def test_video_index_parsed_as_int():
    req, _ = build("--video", "0", "--prompt", "p")
    assert req.video == 0
    req2, _ = build("--video", "clip.mp4", "--prompt", "p", "--ref-image", "r.jpg", "--ref-hint", "red car",
                    "--max-frames", "50", "--save-video", "o.mp4", "--display", "--allow-slow")
    assert req2.video == "clip.mp4" and req2.ref_image == "r.jpg" and req2.ref_hint == "red car"
    assert req2.max_frames == 50 and req2.save_video == "o.mp4" and req2.display and req2.allow_slow


@pytest.mark.slow
def test_success_prints_report_and_run_dir(tmp_path, capsys):
    out = tmp_path / "runs"
    code = cli.main(["--video", clip(tmp_path), "--prompt", "car collision", "--local-only", "--out", str(out),
                     "--tracker", "historical_iou", "--device", "cpu"])
    text = capsys.readouterr().out
    assert code == 0 and str(out) in text and "keyword_fallback" in text and "local_only" in text


def _run_with_summary(monkeypatch, tmp_path, **summary):
    plan = SimpleNamespace(source="llm", source_reason="", yolo_classes=["car"])
    s = {"frames": 10, "avg_fps": 1.0, "spent_usd": 0.0, "scans": 0, "failed_scans": 0, "dropped_scans": 0} | summary
    res = SimpleNamespace(plan=plan, incidents=[], summary=s, run_dir=tmp_path)
    monkeypatch.setattr(cli, "run_search", lambda *a, **k: res)
    return cli.main(["--video", "v.mp4", "--prompt", "p"])


def test_unchecked_scans_are_reported(monkeypatch, tmp_path, capsys):
    assert _run_with_summary(monkeypatch, tmp_path, scans=6, failed_scans=1, dropped_scans=2) == 0
    assert "3 of 6 scans got no answer, so part of the video was not checked." in capsys.readouterr().err


def test_fallback_plan_is_reported(monkeypatch, tmp_path, capsys):
    assert _run_with_summary(monkeypatch, tmp_path, plan_source="keyword_fallback",
                             plan_source_reason="api_error:RateLimitError") == 0
    assert "warning: The VLM could not read the prompt (api_error:RateLimitError)" in capsys.readouterr().err


def test_no_scan_warning_when_every_scan_was_answered(monkeypatch, tmp_path, capsys):
    assert _run_with_summary(monkeypatch, tmp_path, scans=6) == 0
    assert "scans" not in capsys.readouterr().err


def test_fallback_model_flag():
    _, cfg = build("--video", "v.mp4", "--prompt", "p", "--fallback-model", "gemini-3.5-flash-lite")
    assert cfg.vlm.fallback_model == "gemini-3.5-flash-lite"
