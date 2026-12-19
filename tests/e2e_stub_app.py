"""The API with a stand-in search, for checking the demo page in a browser.

Run: python -m uvicorn --app-dir tests e2e_stub_app:app --host 127.0.0.1 --port 8765 (token: e2e-token)
The incident's reasoning is deliberately an HTML tag: the page must show it as text.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from qwerty.api.server import create_app
from qwerty.orchestrator import SearchResult
from qwerty.schemas import Incident, IncidentVerdict


def _stub(request, cfg, progress=None) -> SearchResult:
    for frames in (10, 20, 30, 40):
        time.sleep(0.5)
        if progress is not None:
            progress(frames, 40)
    run_dir = Path(tempfile.mkdtemp(dir=cfg.out_dir))
    (run_dir / "snapshots").mkdir()
    frame = np.full((180, 320, 3), (70, 50, 40), np.uint8)
    cv2.rectangle(frame, (60, 80), (170, 140), (230, 230, 230), -1)
    cv2.rectangle(frame, (150, 90), (260, 150), (60, 160, 240), -1)
    cv2.imwrite(str(run_dir / "snapshots" / "1_during.jpg"), frame)
    (run_dir / "summary.json").write_text(json.dumps({"duration_sec": 8.0}), encoding="utf-8")
    verdict = IncidentVerdict(is_anomaly=True, mode="fast_rule", anomaly_type="collision", severity="high",
                              confidence=0.72, reasoning="<img src=x onerror=alert(1)>",
                              evidence_timestamp="00:04.600", verification_status="unverified_deterministic_fallback")
    incident = Incident(incident_id=1, verdict=verdict, track_ids=[1, 2], start_sec=4.6, peak_sec=5.0, end_sec=6.4,
                        start_timestamp="00:04.600", peak_timestamp="00:05.000", end_timestamp="00:06.400",
                        snapshot_paths=["snapshots/1_during.jpg"])
    return SearchResult(run_dir, None, [incident], {})


app = create_app(runner=_stub, runs_dir=Path(tempfile.mkdtemp(prefix="qwerty-e2e-")), token="e2e-token")
