"""
Collision Timestamp Detector CLI for QWERTY: Autonomous Vision Framework.
Analyzes any video feed or video file and returns the exact timestamps where collisions occur between two cars.

Usage examples:
  python scripts/detect_collisions.py --video path/to/crash_video.mp4
  python scripts/detect_collisions.py --video synthetic --output-json collisions.json --save-video output_crash.mp4
  python scripts/detect_collisions.py --video 0  # Live camera feed
"""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import json
from qwerty.config import QwertyConfig
from qwerty.collision.video_analyzer import VideoCollisionAnalyzer
from scripts.generate_synthetic_stream import generate_synthetic_collision_feed

def main():
    parser = argparse.ArgumentParser(
        description="Detect car-to-car collisions from a video feed and return exact timestamps."
    )
    parser.add_argument(
        "--video",
        type=str,
        default="synthetic",
        help="Input video feed: video file path (.mp4, .avi), camera index ('0'), or 'synthetic' (default)",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to export collision timestamps to JSON (e.g. 'collisions.json')",
    )
    parser.add_argument(
        "--save-video",
        type=str,
        default=None,
        help="Optional path to save annotated output video highlighting collisions (e.g. 'annotated_crash.mp4')",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Video frame rate (default: 30.0 FPS)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum frames to process before finishing",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Inference compute device: 'cuda' (default) or 'cpu'",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run headless without interactive preview window",
    )

    args = parser.parse_args()

    print("=" * 80)
    print("  QWERTY: Autonomous Vision Framework - Car Collision Timestamp Detector")
    print(f"  Source: {args.video} | Target FPS: {args.fps} | Device: {args.device}")
    print("=" * 80)

    config = QwertyConfig()
    config.yolo.device = args.device

    config.yolo.synthetic_fallback = args.video.lower() == "synthetic"

    analyzer = VideoCollisionAnalyzer(config=config, fps=args.fps)

    # Determine video feed source
    if args.video.lower() == "synthetic":
        print("[QWERTY] Generating synthetic highway collision video feed...")
        feed = generate_synthetic_collision_feed(total_frames=args.max_frames or 360)
    elif args.video.isdigit():
        feed = int(args.video)
    else:
        video_path = Path(args.video)
        if not video_path.exists():
            print(f"[Error] Video file not found: {args.video}")
            sys.exit(1)
        feed = str(video_path)

    print("[QWERTY] Analyzing video feed for car-to-car collision timestamps...")

    def progress(current_frame, total_frames, current_fps):
        tot_str = f"/{total_frames}" if total_frames else ""
        print(f"  ... Processing frame {current_frame}{tot_str} ({current_fps:.1f} FPS)")

    # Run analysis
    events = analyzer.analyze(
        video_source=feed,
        max_frames=args.max_frames,
        save_annotated_video=args.save_video,
        display=not args.no_display,
        progress_callback=progress,
    )

    # Output results
    analyzer.print_timestamp_report()

    # Export JSON if requested
    if args.output_json:
        analyzer.save_json(args.output_json)

    if args.save_video:
        print(f"[QWERTY] Annotated video saved to: {args.save_video}")

    # Return timestamps directly to stdout in a clean format
    if events:
        print("Detected Collision Timestamps:")
        for ev in events:
            print(
                f"  - [{ev.start_timestamp} -> {ev.end_timestamp}] Peak Impact at {ev.impact_timestamp}: "
                f"Car #{ev.car_a_id} collided with Car #{ev.car_b_id} (Speed: {ev.impact_speed_kmh:.1f} km/h)"
            )
    else:
        print("No collisions detected in video stream.")

if __name__ == "__main__":
    main()
