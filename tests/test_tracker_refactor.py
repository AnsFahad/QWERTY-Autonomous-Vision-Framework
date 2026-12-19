"""The kinematics and historical-IoU helpers must reproduce the Python tracker's results exactly."""

import pytest

from qwerty.config import CameraConfig, TrackerConfig
from qwerty.tracking.kinematics import update_kinematics
from qwerty.tracking.tracker import HistoricalIoUTrackerPython, historical_iou

# Recorded from the tracker before the helpers were extracted.
EXPECTED = {
    1: ((7.1878471242600765, 0.44559778108904646, -21.05530960632744),
        (-14.717562828770234, -0.9725371501566025, 2.2091134543010105), 0.8223193733280574),
    2: ((-1.2561578613693591, 0.42845192607140914, 2.9991634824998648),
        (-1.0602123696170387, 0.023248359499261028, 0.16273851649484083), 0.9843308152716181),
}
EXPECTED_HIST_IOU = (0.7181008902077152, 0.4500454924994924)


def run_script():
    trk = HistoricalIoUTrackerPython(TrackerConfig(), CameraConfig())
    out = []
    for f in range(20):
        dets = []
        if f != 7:  # one missed frame exercises the historical window
            x = 100 + 6 * f + (2 if f % 3 == 0 else 0)
            dets.append({"bbox": [x, 200, x + 60, 260 + f], "score": 0.9, "class_id": 2, "depth": 30.0 - 0.7 * f})
        x2 = 600 - 4 * f
        dets.append({"bbox": [x2, 300, x2 + 80, 380], "score": 0.8, "class_id": 2, "depth": 12.0 + 0.1 * f})
        out = trk.update(dets, f)
    return trk, out


def test_refactor_keeps_python_tracker_results():
    trk, out = run_script()
    tracks = {t["id"]: t for t in out}
    assert set(tracks) == set(EXPECTED)
    for tid, (vel, acc, stab) in EXPECTED.items():
        assert tracks[tid]["velocity_3d"] == pytest.approx(vel, rel=1e-6)
        assert tracks[tid]["acceleration_3d"] == pytest.approx(acc, rel=1e-6)
        assert tracks[tid]["stability_score"] == pytest.approx(stab, rel=1e-6)
    hist = trk.tracks[1]["history"]
    got = (trk.compute_historical_iou(hist, [205, 200, 265, 275]),
           trk.compute_historical_iou(hist, [180, 200, 240, 272]))
    assert got == pytest.approx(EXPECTED_HIST_IOU, rel=1e-9)


def test_historical_iou_newest_first_with_decay():
    boxes = [[0, 0, 10, 10], [100, 100, 110, 110]]
    assert historical_iou(boxes, [100, 100, 110, 110], decay=0.5, window=2) == pytest.approx(0.5)
    assert historical_iou(boxes, [100, 100, 110, 110], decay=0.5, window=1) == 0.0
    assert historical_iou([], [0, 0, 1, 1], decay=0.9, window=5) == 0.0


def test_update_kinematics_ema():
    state = {"pos_3d": (0.0, 0.0, 10.0), "velocity_3d": (0.0, 0.0, 0.0), "acceleration_3d": (0.0, 0.0, 0.0)}
    update_kinematics(state, (1.0, 0.0, 10.0), 0.5)
    assert state["pos_3d"] == (1.0, 0.0, 10.0)
    assert state["velocity_3d"][0] == pytest.approx(0.35 * 2.0)
    assert state["acceleration_3d"][0] == pytest.approx(0.30 * (0.7 / 0.5))
