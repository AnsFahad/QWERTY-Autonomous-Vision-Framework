"""Write labelled evaluation clips: eval/synthetic_collision.mp4 and its ground truth JSON.

The clip is the v1 synthetic collision feed; the event spans frames 136 to 165 at 30 fps.

    python scripts/make_eval_clips.py [--out eval]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FPS = 30
NOISE_SEED = 0
EVENT = {"type": "collision", "start_sec": 136 / FPS, "end_sec": 165 / FPS}


def _feed():
    spec = importlib.util.spec_from_file_location("generate_synthetic_stream",
                                                  ROOT / "scripts" / "generate_synthetic_stream.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate_synthetic_collision_feed


def make_synthetic_collision(out_dir: str | Path, frames: int = 360) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    video = out_dir / "synthetic_collision.mp4"
    writer = None
    # The feed adds random sensor noise; seed it so every run writes the same clip.
    state = np.random.get_state()
    np.random.seed(NOISE_SEED)
    try:
        for frame in _feed()(total_frames=frames):
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
            writer.write(frame)
    finally:
        np.random.set_state(state)
    writer.release()
    gt = out_dir / "synthetic_collision.json"
    gt.write_text(json.dumps({"video": video.name, "events": [EVENT]}, indent=2), encoding="utf-8")
    return video, gt


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=str(ROOT / "eval"))
    video, gt = make_synthetic_collision(p.parse_args(argv).out)
    print(f"wrote {video} and {gt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
