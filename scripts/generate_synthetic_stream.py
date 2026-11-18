"""
Synthetic Autonomy Stream Generator for QWERTY Framework.
Creates realistic road perspective video simulating autonomous driving with normal traffic
and deliberate anomalies (Emergency Braking, Erratic Swerving, TTC Hazard, Zone Intrusion).
"""
import cv2
import numpy as np
from typing import Generator, Tuple

def create_synthetic_road_frame(w: int = 640, h: int = 480) -> np.ndarray:
    """Create a realistic autonomous vehicle camera road background."""
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # Sky gradient
    horizon = int(h * 0.42)
    for y in range(horizon):
        intensity = int(120 + 80 * (y / horizon))
        img[y, :] = (intensity + 30, intensity + 15, intensity - 10)

    # Road surface (dark asphalt)
    for y in range(horizon, h):
        factor = (y - horizon) / (h - horizon)
        road_val = int(45 + 25 * factor)
        img[y, :] = (road_val, road_val + 2, road_val + 4)

    # Perspective Lane Markings
    lane_color = (220, 220, 230)
    vp_x, vp_y = w // 2, horizon

    # Left & Right road edges
    cv2.line(img, (vp_x - 30, vp_y), (0, h), (90, 90, 95), 3, cv2.LINE_AA)
    cv2.line(img, (vp_x + 30, vp_y), (w, h), (90, 90, 95), 3, cv2.LINE_AA)

    # Lane dividing lines
    cv2.line(img, (vp_x - 10, vp_y), (int(w * 0.28), h), lane_color, 2, cv2.LINE_AA)
    cv2.line(img, (vp_x + 10, vp_y), (int(w * 0.72), h), lane_color, 2, cv2.LINE_AA)

    # Dashed center line
    for step in range(8):
        y_start = int(horizon + (h - horizon) * (step / 8.0) ** 1.5)
        y_end = int(horizon + (h - horizon) * ((step + 0.5) / 8.0) ** 1.5)
        cv2.line(img, (vp_x, y_start), (vp_x, y_end), (0, 215, 255), 2, cv2.LINE_AA)

    return img


def draw_synthetic_vehicle(img: np.ndarray, x: float, y: float, w: float, h: float, color: Tuple[int, int, int]):
    """Draw simple 2.5D vehicle sprite."""
    x1, y1 = int(x - w * 0.5), int(y - h)
    x2, y2 = int(x + w * 0.5), int(y)

    # Vehicle body
    cv2.rectangle(img, (x1, y1 + int(h * 0.3)), (x2, y2), color, -1)
    # Cabin / Roof
    cabin_x1 = x1 + int(w * 0.15)
    cabin_x2 = x2 - int(w * 0.15)
    cabin_y1 = y1
    cabin_y2 = y1 + int(h * 0.4)
    cv2.rectangle(img, (cabin_x1, cabin_y1), (cabin_x2, cabin_y2), (min(255, color[0] + 30), min(255, color[1] + 30), min(255, color[2] + 30)), -1)

    # Windshield / glass
    cv2.rectangle(img, (cabin_x1 + 3, cabin_y1 + 3), (cabin_x2 - 3, cabin_y2 - 2), (200, 220, 240), -1)
    # Taillights
    tail_w = max(3, int(w * 0.15))
    tail_h = max(2, int(h * 0.15))
    cv2.rectangle(img, (x1 + 3, y2 - tail_h - 4), (x1 + 3 + tail_w, y2 - 4), (0, 0, 230), -1)
    cv2.rectangle(img, (x2 - 3 - tail_w, y2 - tail_h - 4), (x2 - 3, y2 - 4), (0, 0, 230), -1)


def generate_synthetic_frames(total_frames: int = 400, w: int = 640, h: int = 480) -> Generator[np.ndarray, None, None]:
    """
    Generator yielding realistic video frames with vehicles exhibiting:
    1. Normal cruising traffic
    2. Severe emergency braking (Kinematic Anomaly)
    3. Sudden swerve across corridor (Erratic Swerve)
    4. Fast head-on approaching vehicle (Critical TTC Hazard)
    """
    base_bg = create_synthetic_road_frame(w, h)

    # Object states
    # Car 1: Cruising in left lane
    car1_z = 35.0
    car1_vz = -0.3

    # Car 2: Leading car in center lane -> Will perform Emergency Braking at frame 90
    car2_z = 25.0
    car2_vz = -0.4
    car2_brake = False

    # Car 3: Vehicle in right lane -> Will perform Erratic Swerve across center at frame 150
    car3_x_lane = 0.70
    car3_z = 20.0
    car3_vz = -0.35

    # Car 4: Fast approaching vehicle in oncoming/central lane (Critical TTC) starting at frame 230
    car4_active = False
    car4_z = 40.0
    car4_vz = -1.8

    for frame_id in range(total_frames):
        frame = base_bg.copy()

        # Update Car 1 (Normal cruising)
        car1_z += car1_vz
        if car1_z < 8.0:
            car1_z = 42.0

        scale1 = 700.0 / car1_z
        u1 = int((w * 0.5) - (1.6 * scale1))
        v1 = int((h * 0.42) + (1.35 * scale1))
        vw1 = int(1.8 * scale1)
        vh1 = int(1.5 * scale1)
        draw_synthetic_vehicle(frame, u1, v1, vw1, vh1, (180, 50, 50))

        # Update Car 2 (Emergency Braking scenario)
        if 90 <= frame_id <= 140:
            car2_vz = max(0.0, car2_vz + 0.08)  # Rapid deceleration (emergency braking!)
            car2_brake = True
        elif frame_id > 140:
            car2_vz = -0.35
            car2_brake = False

        car2_z += car2_vz
        if car2_z < 7.0:
            car2_z = 32.0

        scale2 = 700.0 / car2_z
        u2 = int(w * 0.5)
        v2 = int((h * 0.42) + (1.35 * scale2))
        vw2 = int(1.8 * scale2)
        vh2 = int(1.5 * scale2)
        # Red vehicle with bright brake lights when decelerating
        draw_synthetic_vehicle(frame, u2, v2, vw2, vh2, (30, 30, 220) if car2_brake else (60, 60, 180))

        # Update Car 3 (Erratic Swerve scenario)
        if 160 <= frame_id <= 210:
            car3_x_lane -= 0.008  # Swerving sharply across the active pathway
        elif frame_id > 210:
            car3_x_lane += 0.005

        car3_z += car3_vz
        if car3_z < 6.0:
            car3_z = 30.0
            car3_x_lane = 0.70

        scale3 = 700.0 / car3_z
        u3 = int(w * car3_x_lane)
        v3 = int((h * 0.42) + (1.35 * scale3))
        vw3 = int(1.8 * scale3)
        vh3 = int(1.5 * scale3)
        draw_synthetic_vehicle(frame, u3, v3, vw3, vh3, (40, 160, 60))

        # Update Car 4 (Critical TTC Approaching hazard)
        if frame_id >= 240:
            car4_active = True
            car4_z += car4_vz
            if car4_z < 3.0:
                car4_z = 38.0

            scale4 = 700.0 / car4_z
            u4 = int((w * 0.5) + (0.4 * scale4))
            v4 = int((h * 0.42) + (1.35 * scale4))
            vw4 = int(1.9 * scale4)
            vh4 = int(1.6 * scale4)
            draw_synthetic_vehicle(frame, u4, v4, vw4, vh4, (200, 140, 20))

        # Add camera vibration / slight sensor noise
        noise = np.random.normal(0, 2, frame.shape).astype(np.int16)
        noisy_frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        yield noisy_frame


def generate_synthetic_collision_feed(
    total_frames: int = 360, w: int = 640, h: int = 480
) -> Generator[np.ndarray, None, None]:
    """
    Generate realistic video feed simulating two cars colliding at known timestamps:
      - Car 1 (Blue): Cruising in center lane at 45 km/h.
      - Car 2 (Red): Fast approaching vehicle at 85 km/h.
      - Collision event occurs between Frame 135 (~00:04.500) and Frame 165 (~00:05.500).
      - Peak physical impact at Frame 144 (~00:04.800).
    """
    base_bg = create_synthetic_road_frame(w, h)

    # Car 1: Leading blue car in center lane
    car1_x = w * 0.50
    car1_z = 24.0
    car1_vz = -0.12

    # Car 2: Fast trailing red car overtaking in left lane
    car2_x = w * 0.28
    car2_z = 36.0
    car2_vz = -0.26

    is_colliding = False
    post_collision = False

    for frame_id in range(total_frames):
        frame = base_bg.copy()

        # Update Car 1
        if 115 <= frame_id < 135:
            # Car 1 slows down
            car1_vz = max(-0.04, car1_vz + 0.008)

        # Car 2 aggressively swerves across lanes towards Car 1
        if 115 <= frame_id <= 135:
            car2_x += (w * 0.50 - w * 0.28) / 20.0

        # Collision impact dynamics
        if 136 <= frame_id <= 165:
            is_colliding = True
            car2_vz = -0.05
            car1_vz = -0.06
            car1_x += 0.5
            car2_x -= 0.5
        elif frame_id > 165:
            is_colliding = False
            post_collision = True
            car1_vz = max(0.0, car1_vz + 0.005)
            car2_vz = max(0.0, car2_vz + 0.005)

        car1_z += car1_vz
        car2_z += car2_vz

        # In collision, depth is forced equal
        if is_colliding:
            car2_z = car1_z + 0.3

        # Render Car 1 (Blue)
        scale1 = 700.0 / max(1.0, car1_z)
        u1 = int(car1_x)
        v1 = int((h * 0.42) + (1.35 * scale1))
        vw1 = int(1.8 * scale1)
        vh1 = int(1.5 * scale1)
        draw_synthetic_vehicle(frame, u1, v1, vw1, vh1, (180, 70, 40))

        # Render Car 2 (Red)
        scale2 = 700.0 / max(1.0, car2_z)
        u2 = int(car2_x)
        v2 = int((h * 0.42) + (1.35 * scale2))
        vw2 = int(1.8 * scale2)
        vh2 = int(1.5 * scale2)
        draw_synthetic_vehicle(frame, u2, v2, vw2, vh2, (30, 30, 220))

        # Draw crash impact flash / debris during physical collision
        if is_colliding:
            cx = int((u1 + u2) * 0.5)
            cy = int((v1 + v2) * 0.5) - int(vh1 * 0.3)
            # Orange/yellow impact sparks
            for _ in range(8):
                sp_x = int(cx + np.random.normal(0, 15))
                sp_y = int(cy + np.random.normal(0, 10))
                cv2.circle(frame, (sp_x, sp_y), 3, (0, 220, 255), -1)

        # Mild sensor noise
        noise = np.random.normal(0, 1.5, frame.shape).astype(np.int16)
        noisy_frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        yield noisy_frame


if __name__ == "__main__":
    print("[QWERTY] Testing synthetic stream generator...")
    gen = generate_synthetic_frames(60)
    first_frame = next(gen)
    print(f"Generated frame with shape: {first_frame.shape}")
    cv2.imwrite("assets/sample_synthetic_frame.jpg", first_frame)
    print("Saved sample frame to assets/sample_synthetic_frame.jpg")
