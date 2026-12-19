"""
Live Inference CLI for QWERTY: Autonomous Vision Framework.
Executes live inference over webcam, video file, or realistic synthetic road stream.
"""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import cv2
import time

from qwerty.config import QwertyConfig
from qwerty.pipeline.live_engine import LiveInferenceEngine
from scripts.generate_synthetic_stream import generate_synthetic_frames

def main():
    parser = argparse.ArgumentParser(
        description="QWERTY: Autonomous Vision Framework - Live Inference & Anomaly Detection"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="synthetic",
        help="Input source: 'synthetic' (default), camera index ('0'), or video file path (.mp4)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Inference compute device: 'cuda' (GPU) or 'cpu'",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="YOLO model weights file (default: 'yolov8n.pt')",
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Path to save output video (e.g. 'output.mp4')",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum frames to process before exiting",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run in headless mode without GUI window",
    )

    args = parser.parse_args()

    print("=" * 65)
    print("  QWERTY: Autonomous Vision Framework")
    print("  Live Inference & Automated Anomaly Detection Engine")
    print(f"  Source: {args.source} | Device: {args.device} | Model: {args.model}")
    print("=" * 65)

    config = QwertyConfig()
    config.yolo.device = args.device
    config.yolo.model_name = args.model
    config.yolo.synthetic_fallback = args.source == "synthetic"

    engine = LiveInferenceEngine(config)

    # Setup frame generator
    if args.source == "synthetic":
        print("[QWERTY] Running on synthetic autonomous vehicle stream...")
        frame_source = generate_synthetic_frames(total_frames=args.max_frames or 1000)
    elif args.source.isdigit():
        cam_idx = int(args.source)
        print(f"[QWERTY] Connecting to camera device #{cam_idx}...")
        frame_source = cam_idx
    else:
        video_path = args.source
        if not Path(video_path).exists():
            print(f"Error: Video file not found: {video_path}")
            sys.exit(1)
        print(f"[QWERTY] Loading video file: {video_path}...")
        frame_source = video_path

    # Run stream loop
    t_start = time.perf_counter()
    frame_idx = 0
    total_anomalies = 0

    try:
        for info in engine.run_stream(
            source=frame_source,
            display=not args.no_display,
            max_frames=args.max_frames,
            save_output=args.save,
        ):
            frame_idx = info["frame_id"]
            total_anomalies += info["num_anomalies"]

            if info["num_anomalies"] > 0:
                for anom in info["anomalies"]:
                    print(
                        f"  [FRAME {frame_idx:04d}] ! {anom['type_name']} Alert: "
                        f"Track #{anom['track_id']} (Severity: {anom['severity']:.2f}) - {anom['message']}"
                    )

            if frame_idx % 60 == 0:
                lats = info["latencies_ms"]
                print(
                    f"[STATUS] Frame {frame_idx:04d} | Speed: {info['fps']:.1f} FPS | "
                    f"Active Tracks: {info['num_tracks']} | "
                    f"Latencies: YOLO={lats.get('YOLO', 0):.1f}ms, Depth={lats.get('Depth', 0):.1f}ms, "
                    f"Tracker={lats.get('Tracker', 0):.2f}ms"
                )

    except KeyboardInterrupt:
        print("\n[QWERTY] Interrupted by user.")

    total_time = time.perf_counter() - t_start
    avg_fps = frame_idx / max(total_time, 1e-4)

    print("\n" + "=" * 65)
    print("                     SESSION SUMMARY")
    print("=" * 65)
    print(f"Total Frames Processed:   {frame_idx}")
    print(f"Total Session Duration:   {total_time:.2f} s")
    print(f"Average Pipeline Speed:   {avg_fps:.1f} FPS")
    print(f"Total Anomalies Caught:   {total_anomalies}")
    print("=" * 65)

if __name__ == "__main__":
    main()
