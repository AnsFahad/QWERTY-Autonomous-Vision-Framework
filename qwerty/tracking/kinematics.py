"""EMA-smoothed velocity and acceleration, shared by the Python tracker and ByteTrack mode."""

from __future__ import annotations

from typing import Any

ALPHA_V = 0.65
ALPHA_A = 0.70


def update_kinematics(state: dict[str, Any], new_pos: tuple[float, float, float], dt: float) -> None:
    """Move `state` to `new_pos` and update its smoothed `velocity_3d` and `acceleration_3d` in place."""
    old_pos = state["pos_3d"]
    old_v = state["velocity_3d"]
    old_a = state["acceleration_3d"]

    smooth_v = tuple(
        ALPHA_V * old_v[i] + (1.0 - ALPHA_V) * ((new_pos[i] - old_pos[i]) / dt) for i in range(3)
    )
    smooth_a = tuple(
        ALPHA_A * old_a[i] + (1.0 - ALPHA_A) * ((smooth_v[i] - old_v[i]) / dt) for i in range(3)
    )

    state["pos_3d"] = new_pos
    state["velocity_3d"] = smooth_v
    state["acceleration_3d"] = smooth_a
