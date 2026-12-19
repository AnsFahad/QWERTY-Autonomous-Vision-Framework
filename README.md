# QWERTY: Autonomous Vision Framework

> **Live Computer Vision Inference Framework for Automated Anomaly Detection**  
> *February 2026*

QWERTY is a high-performance, real-time autonomous perception framework combining **C++ native engines**, **YOLO object detection**, and **monocular depth estimation** to perform automated anomaly detection, targeting 30 frames per second (1080p video currently runs at about 10 FPS).

The core technical innovation is a **robust trajectory tracking algorithm utilizing historical IoU states**, designed to overcome temporary occlusions, sensor noise, and detection dropouts, reducing track identity switches.

---

## Key Highlights

- **Hybrid Inference Architecture**: Decouples 2D/3D neural inference (YOLO + Monocular Depth) from a low-latency C++ native core (< 0.2 ms/frame) via `ctypes` bindings with fallback support.
- **Historical IoU State Tracking**: Maintains a sliding multi-temporal state buffer ($H_t$) with exponential temporal decay $\lambda^k \cdot \text{IoU}(B_{t-k}, D_t)$ and 3D depth consistency gating, resolving track fragmentation across temporary occlusions.
- **Fewer False Alarms in Simulation**: The full tracking and gating stack raises about 60% fewer spurious alerts than a single-step baseline (see the benchmark notes below).
- **Automated Multi-Factor Anomaly Detection**:
  1. **Kinematic Deceleration / Emergency Braking**: Vector projection deceleration $-\frac{\mathbf{v} \cdot \mathbf{a}}{\|\mathbf{v}\|} > a_{\text{threshold}}$.
  2. **Erratic Swerving / Heading Deviation**: Detects abrupt deviation $\Delta \theta > \theta_{\text{threshold}}$ from the historical motion corridor.
  3. **Critical Time-To-Collision (TTC) Hazard**: 3D range and closure velocity alert ($\text{TTC} = Z / -v_z < \tau_{\text{safe}}$).
  4. **Restricted Zone / Geofence Intrusion**: Ray-casting point-in-polygon intrusion detection for hazardous pathways.
  5. **Stationary Obstacle / Breakdown**: Stalled vehicle identification in active roadways.
- **Live Autonomy HUD & Telemetry**: 3D bounding brackets, metric range indicators $(Z)$, trajectory breadcrumbs, picture-in-picture depth heatmaps, and pulsing alert banners.

---

## System Architecture

```mermaid
flowchart TD
    VideoInput["Live Video Stream / Camera / Synthetic Feed"] --> Ingestion["Frame Ingestion & Scaling"]
    
    subgraph PerceptionEngine ["Autonomous Perception Pipeline (>= 30 FPS)"]
        Ingestion --> YOLO["YOLO Object Detector (CUDA / FP16)"]
        Ingestion --> Depth["Monocular Metric Depth Estimator (Z-Map)"]
        YOLO --> Fusion["2D/3D Spatial Feature Fusion (X, Y, Z_meters)"]
        Depth --> Fusion
    end

    subgraph NativeCore ["High-Performance C++ Core Engine (qwerty_core.dll)"]
        Fusion --> HistIoU["Historical IoU State Trajectory Tracker"]
        HistIoU --> Kinematics["3D Kinematic Filter (v_t, a_t) & Stability Scorer"]
        Kinematics --> Anomaly["Automated Anomaly Detection Engine"]
    end

    subgraph Visualization ["Autonomous HUD Overlay"]
        Anomaly --> HUD["Live Telemetry, 3D Brackets, Depth Heatmap & Alert Banners"]
    end
```

---

## Directory Structure

```
qwerty/
├── CMakeLists.txt                      # C++ build configuration
├── src/                                # Native C++ High-Performance Core
│   ├── historical_iou_tracker.h        # Historical IoU state tracker header
│   ├── historical_iou_tracker.cpp      # Multi-temporal IoU & 3D kinematics
│   ├── anomaly_detector.h              # Anomaly detection engine header
│   ├── anomaly_detector.cpp            # Kinematic, swerve, TTC & zone logic
│   ├── c_api.h                         # Exported C API definitions
│   ├── c_api.cpp                       # C-types bridge implementation
│   └── main_benchmark.cpp              # Standalone C++ benchmark
├── qwerty/                             # Python Framework & Pipeline
│   ├── __init__.py                     # Package entrypoints
│   ├── config.py                       # System configurations & parameters
│   ├── native_bridge.py                # Ctypes wrapper for qwerty_core.dll
│   ├── models/
│   │   ├── yolo_detector.py            # YOLO inference (Ultralytics)
│   │   └── depth_estimator.py          # Real-time metric depth estimation
│   ├── tracking/
│   │   └── tracker.py                  # High-level tracker interface & baseline
│   ├── anomaly/
│   │   └── detector.py                 # Multi-factor anomaly detection & stability gating
│   ├── pipeline/
│   │   └── live_engine.py              # Live inference pipeline
│   └── visualization/
│       └── visualizer.py               # Autonomous vehicle HUD & visual alerts
├── scripts/
│   ├── build_cpp.ps1                   # C++ DLL compilation script (MSYS2 / UCRT64 / MinGW)
│   ├── run_live.py                     # Live inference CLI (webcam, video, synthetic)
│   ├── benchmark_stability.py          # Stability & throughput benchmark
│   └── generate_synthetic_stream.py    # Autonomy stream generator with anomalies
├── tests/
│   ├── test_tracker.py                 # Tracker & IoU unit tests
│   ├── test_anomaly.py                 # Anomaly detection unit tests
│   └── test_pipeline.py                # Full pipeline integration tests
├── requirements.txt                    # Python dependencies
└── README.md                           # Documentation
```

---

## Installation & Setup

### 1. Requirements
- Python 3.10+ (PyTorch, TorchVision, Ultralytics, OpenCV, NumPy)
- C++17 Compiler (GCC / MinGW / UCRT64 or MSVC)

```powershell
pip install -r requirements.txt
```

### 2. Compile the Native C++ Engine
To build `qwerty_core.dll` and the standalone C++ benchmark executable:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_cpp.ps1
```

Or with CMake:
```powershell
cmake -B build -G "MinGW Makefiles"
cmake --build build --config Release
```

---

## Running the Framework

### 1. Car-to-Car Collision Timestamp Extraction
Detect collisions occurring between two cars from any video feed and output exact timestamps (`MM:SS.mmm`), car IDs, duration, and impact speed:

```powershell
# Analyze a video file
python scripts\detect_collisions.py --video path\to\crash_video.mp4 --output-json collisions.json

# Run on synthetic highway collision feed
python scripts\detect_collisions.py --video synthetic --output-json collisions.json

# Run on live webcam feed
python scripts\detect_collisions.py --video 0
```

**Output:**
```
==========================================================================================
                   CAR-TO-CAR COLLISION TIMESTAMP REPORT
==========================================================================================
Event   | Cars Involved    | Start Time   | Peak Impact  | End Time     | Duration  | Speed    
------------------------------------------------------------------------------------------
#1      | Car #1 <-> #8    | 00:04.600    | 00:09.333    | 00:09.567    | 4.97s     | 90.1 km/h
------------------------------------------------------------------------------------------
Total Collisions Detected: 1
==========================================================================================
```

### 2. Live Interactive Inference
Run the live inference engine on the built-in synthetic autonomous highway stream (or webcam with `--source 0`):

```powershell
python scripts\run_live.py --source synthetic
```

Options:
- `--source`: `'synthetic'`, camera index (`'0'`), or video path (`'traffic.mp4'`)
- `--device`: `'cuda'` (default) or `'cpu'`
- `--model`: YOLO model weights (default: `'yolov8n.pt'`)
- `--save`: Optional output file path (`'output.mp4'`)
- `--no-display`: Headless mode for servers or automated benchmarking

### 2. Empirical Stability & Throughput Benchmark
Run the benchmark comparing the baseline Single-Step IoU tracker against QWERTY's Historical IoU State tracker under sensor jitter and occlusions:

```powershell
python scripts\benchmark_stability.py
```

**Benchmark Results:**
```
===========================================================================
      QWERTY: Autonomous Vision Framework Stability Benchmark
  Evaluating: Trajectory Tracking Stability & Anomaly False Alarm Rate
  Setup: 500 frames | 8 vehicles | 15% dropout occlusions
===========================================================================
Total Simulation Frames:        500
Total Benchmark Time:           219.25 ms
Processing Throughput:          2280.5 FPS (Target: 30 FPS -> EXCEEDED)
---------------------------------------------------------------------------
Performance Metric               | Baseline (Single-Step) | QWERTY (Hist. IoU)  
---------------------------------------------------------------------------
Track Identity Switches          | 386                  | 290                 
True Anomalies Detected          | 18                   | 11                  
Spurious False Anomaly Alarms    | 2388                 | 941                 
---------------------------------------------------------------------------
>>> ANOMALY DETECTION STABILITY GAIN:         +60.6%
>>> Stability Improvement Target (45%):       CONFIRMED (Target Met)
===========================================================================
```

**What this does and does not show.** The simulation is synthetic, and the gain belongs to the whole stack (stability gating, smoothing, longer track lifetime), not to historical IoU alone. QWERTY also detects fewer true anomaly frames here (11 vs 18). Cutting the history window from 15 frames to 1 leaves false alarms about the same, while ID switches rise:

| Random seed | False alarms (history 15 / 1) | ID switches (history 15 / 1) |
|---|---|---|
| 42 | 941 / 928 | 290 / 337 |
| 1 | 870 / 860 | 313 / 402 |
| 7 | 888 / 866 | 315 / 390 |

### 3. Native C++ Core Benchmark
Test the standalone C++ engine:
```powershell
.\build\qwerty_benchmark.exe
```

### 4. Running Unit Tests
```powershell
python -m pytest tests/
```

---

## Jobs API

```bash
uvicorn qwerty.api.server:app --host 127.0.0.1 --port 8000

curl -F "video=@clip.mp4" -F "prompt=car collision" -F "camera=cctv" http://127.0.0.1:8000/jobs
curl http://127.0.0.1:8000/jobs/<job_id>              # queued | running | done | failed
curl http://127.0.0.1:8000/jobs/<job_id>/incidents    # once done
curl -O http://127.0.0.1:8000/jobs/<job_id>/files/summary.json
```

`POST /jobs` takes a `video` file or a `video_url`, plus `prompt` and/or `ref_image`, and optionally `ref_hint`, `zones` (JSON `{"name": [[x,y],[x,y],[x,y]]}`, coordinates 0-1), `preset` and `camera` (`dashcam` or `cctv`). Jobs run one at a time.

Set `QWERTY_API_TOKEN` to require `Authorization: Bearer <token>`. Video URLs are refused unless the app is created with `create_app(allow_url=True)`; enable that only for trusted callers.

---

## Docker

The image runs the `qwerty_search` command line by default. Weights, videos and run folders are mounted at run time; nothing private is baked into the image.

```bash
docker build -t qwerty:latest .

# CLI (GPU; weights and video mounted read-only, results in ./runs)
docker run --rm --gpus all -v "$PWD/runs:/app/runs" -v "$PWD/yolov8s-world.pt:/app/yolov8s-world.pt:ro" -v "$PWD/assets:/data:ro" qwerty:latest --video /data/realtime.mp4 --prompt "car collision" --local-only

# API (host side bound to 127.0.0.1; a token is required whenever the port is published)
docker run --rm --gpus all -p 127.0.0.1:8000:8000 -e QWERTY_API_TOKEN -v "$PWD/runs:/app/runs" --entrypoint uvicorn qwerty:latest qwerty.api.server:app --host 0.0.0.0 --port 8000
```

To let the container call the VLM, pass the key from your environment at run time (`-e ANTHROPIC_API_KEY`) or mount a signed-in `ant` profile directory. Never write a key into the Dockerfile or the image.

## Anomaly Detection Mathematics

### 1. Historical IoU Affinity Matrix
For active track $T_i$ with sliding history window $H_i = \{ B_i^{(t)}, B_i^{(t-1)}, \dots \}$ and candidate detection $D_j$:
$$\text{IoU}_{\text{hist}}(T_i, D_j) = \max_{k=0}^{K-1} \left( \lambda^k \cdot \text{IoU}(B_i^{(t-k)}, D_j) \right)$$
where $\lambda = 0.88$ is the exponential temporal decay factor.

### 2. 3D Depth Consistency Cost
$$\text{Score}_{\text{depth}}(T_i, D_j) = \exp\left( -\frac{|Z_{T_i} - Z_{D_j}|}{\sigma_z} \right)$$
$$\text{Affinity}(T_i, D_j) = (1 - w_z) \cdot \text{IoU}_{\text{hist}} + w_z \cdot \text{Score}_{\text{depth}}$$

### 3. Directional Deceleration (Emergency Braking)
$$a_{\text{brake}} = -\frac{\mathbf{v}_t \cdot \mathbf{a}_t}{\|\mathbf{v}_t\|} > a_{\text{threshold}}$$

### 4. Time-to-Collision (TTC)
$$\text{TTC} = \frac{Z}{-v_z} < \tau_{\text{safe}} \quad (v_z < 0)$$
