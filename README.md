# QWERTY: Autonomous Vision Framework

Find incidents in video by describing them in plain words, by showing a reference photo, or both. QWERTY runs a local detector, tracker and monocular depth estimate on every frame, and calls a vision-language model (VLM) only to read the prompt, describe the reference photo, check candidates and look for actions the local rules cannot express.

```bash
python scripts/qwerty_search.py --video clip.mp4 --prompt "car collision" --camera cctv --local-only
```

The repository also holds [v1](#v1-native-tracker-and-collision-tools): a C++ historical-IoU tracker with its collision tools. It still works, and v2 can use its tracker.

---

## Highlights

- **Three ways to search:** fast local rules (collisions, missing helmets, loitering, zone entry, abandoned objects and more), a reference photo of one vehicle or person, and VLM scans for anything else.
- **Runs on a small GPU:** about 29 frames per second at 1080p on an RTX 3050 Laptop with 4 GB.
- **Works offline:** with `--local-only` no frame leaves the machine (the first run downloads the model weights).
- **Two VLM providers:** the default provider or Google Gemini, chosen by the model id.
- **Fails safe:** if the VLM cannot check a candidate, it is kept and labelled unverified. A spend cap and rate limits bound every run.
- **Ways to run it:** command line, HTTP jobs API with a web page, or Docker.

---

## How it works

```mermaid
flowchart TD
    Prompt["Prompt in plain words"] --> Compiler["Prompt compiler<br/>(VLM, or keyword rules offline)"]
    Compiler --> Plan["Detection plan<br/>classes, rules, what to scan for"]
    Photo["Reference photo (optional)"] --> Matcher
    Video["Video file, webcam or stream"] --> Source["Frame source<br/>timestamps and stride"]

    subgraph EveryFrame ["Every frame, on this machine"]
        Source --> Perception["YOLO-World detector, ByteTrack, monocular depth"]
        Perception --> Rules["Fast rules and episode tracker"]
        Perception --> Matcher["OpenCLIP photo matcher"]
        Perception --> Sampler["Scan sampler<br/>(only if the plan asks)"]
    end

    Plan --> Perception
    Plan --> Rules
    Plan --> Sampler

    subgraph Background ["Background threads"]
        Verify["Verify lane"]
        Scan["Scan lane"]
        VLM["VLM client: default provider or Google Gemini<br/>spend cap and rate limits"]
        Verify --> VLM
        Scan --> VLM
    end

    Rules -->|candidates| Verify
    Matcher -->|candidates| Verify
    Sampler -->|frame samples| Scan

    VLM -->|confirmed| Log["Incident log<br/>merges repeats into episodes"]
    VLM -->|rejected| Rejected["rejected.jsonl"]
    Verify -->|no VLM or failed check: kept, unverified| Log
    Scan -->|no VLM: interaction or speed, unverified| Log
    Log --> Reports["incidents.json / csv / jsonl, snapshots, summary.json"]
```

The frame loop never waits for the VLM: candidates and samples are queued, and the replies come back to the main loop.

---

## Installation & Setup

Needs Python 3.10 to 3.12, git and, for real-time speed, an NVIDIA GPU with CUDA.

```bash
# GPU builds of PyTorch first (CUDA 12.1), then the rest
pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1 torchvision==0.20.1
pip install -c constraints.txt -r requirements.txt
```

Model weights are downloaded on first use.

To check or scan with a VLM, set a key in the environment: `ANTHROPIC_API_KEY` for the default provider, or `GEMINI_API_KEY` for Google. Without one, use `--local-only`.

The C++ engine is only needed for the v1 tools and `--tracker historical_iou` (without it, a Python fallback is used). Building it needs a C++17 compiler; `build_cpp.ps1` expects MSYS2 UCRT64 GCC:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_cpp.ps1
```

Or with CMake:

```powershell
cmake -B build -G "MinGW Makefiles"
cmake --build build --config Release
```

---

## Running an incident search

```bash
# offline: no frame leaves the machine
python scripts/qwerty_search.py --video clip.mp4 --prompt "car collision" --camera cctv --local-only

# find one vehicle or person from a photo
python scripts/qwerty_search.py --video clip.mp4 --ref-image van.png --ref-hint "dark van"

# zones in 0-1 coordinates, with VLM verification and a spend cap
python scripts/qwerty_search.py --video rtsp://camera/stream --prompt "person enters the loading bay" --zone "loading bay=0.1,0.5;0.6,0.5;0.6,1;0.1,1" --budget-usd 1
```

---

### Modes

| Mode | Triggered by | What decides |
|---|---|---|
| `fast_rule` | prompts the local rules cover: collisions, objects present or absent, missing worn items (helmets), people or objects coming close, loitering, sudden speed, zone entry, abandoned objects | geometry, depth and time on every frame |
| `visual_match` | `--ref-image` | OpenCLIP similarity on tracked objects (`--sim-threshold`) |
| `semantic_action` | prompts no rule covers ("someone climbs the fence") | sampled clips sent to the VLM scan lane |

`--camera dashcam` (default) uses time-to-collision from the moving camera; `--camera cctv` uses a fixed-camera rule that ignores vehicles that only overlap on screen. `--tracker historical_iou` switches to the v1 C++ tracker.

Candidates from every mode go to the VLM for verification unless `--local-only` is set. A candidate the VLM cannot check (no key, timeout, refusal, rate limit, budget reached) is kept and labelled `unverified_deterministic_fallback`; one it rejects is dropped into `rejected.jsonl` unless `--no-verify` is set.

### Outputs

Each run writes a folder under `runs/` (or `--out`):

| File | Contents |
|---|---|
| `incidents.json`, `incidents.csv` | one record per incident: mode, type, start and end time, track IDs, confidence, verification status, VLM reason |
| `incidents.jsonl` | the same records, appended as soon as each incident closes (useful on live streams) |
| `snapshots/`, `montages/` | the boxed frames and contact sheets each incident was judged on |
| `rejected.jsonl` | candidates the VLM rejected |
| `plan.json` | how the prompt was compiled into classes, rules and scans |
| `summary.json` | frame counts, FPS, per-stage timings (`stage_ms` p50/p95), VLM calls and spend per lane, and how many scans went unanswered (`failed_scans`, `dropped_scans` out of `scans`) |
| `vlm_calls.jsonl` | one line per VLM call: lane, model, tokens, cost, latency, stop reason; never the frames or the key |

`--save-video out.mp4` adds an annotated copy; `--display` shows it live.

### Presets and speed

Measured on an RTX 3050 Laptop GPU (4 GB) with `assets/realtime.mp4` (1080p), `--local-only`, headless:

| Preset | Detector | FPS | Use |
|---|---|---|---|
| `fast` | YOLO-World S at 480 px | 28.5 | live streams on small GPUs |
| `balanced` (default) | YOLO-World S at 640 px | 30.0 | general use |
| `max` | YOLO-World L v2 at 1280 px, OpenCLIP ViT-L-14 | 10.9 | recorded files only (`--allow-slow` to force it on a live source) |

Perception takes about 25 ms per frame at p50 on `balanced` and `fast`, and 83 ms on `max`.

### Cost

The VLM has four lanes: `compile` (read the prompt, once per run), `classify` (describe the reference photo), `verify` (check candidates) and `scan` (semantic actions). Each run has a spend cap (`--budget-usd`, default $2.00). Before every call the worst case for its tokens is reserved against the cap, including a second attempt when the server falls back to another model, so a run stays within it. Scans may spend at most half the cap, so verification always has budget left. Scans also have their own calls-per-minute limit (18 by default), separate from the compile, classify and verify calls (12), so a busy scan never rate-limits verification. `--scan-model` can put the scan lane on a cheaper model; `eval/README.md` shows how to check that it finds as much on your clips. Actual calls and spend per lane are in `summary.json` after each run.

### VLM provider

The model id picks the provider. Ids that start with `gemini` go to the Google Gemini API (AI Studio); any other id goes to the default provider. Set the model with `--model` or `QWERTY_VLM_MODEL`, and the scan lane with `--scan-model`. The two lanes may use different providers.

```bash
# Google: put the AI Studio key in GEMINI_API_KEY (or GOOGLE_API_KEY) first
python scripts/qwerty_search.py --video clip.mp4 --prompt "car collision" --model gemini-3.8-flash
```

Budget, rate limits and fallbacks work the same on both providers. Google calls are priced at the paid rates in `qwerty/vlm_client.py`, which are the rates after the 2026 promotion ends. Free-tier calls are counted at those rates too, so the cap errs high. An unknown model id is priced at the most expensive row. Free-tier request limits are low: calls over the limit come back rate-limited, and their candidates stay unverified.

On Google's free tier, the content you send may be used to improve Google's products and may be read by human reviewers. Send only clips you are allowed to share; use a paid key or `--local-only` for real footage. In the EEA, Switzerland and the UK, Google allows only paid keys for apps that serve users.

### Privacy

- `--local-only` keeps every frame on the machine; the presets and rules work the same, and incidents are reported unverified.
- Otherwise the VLM receives the prompt, the reference photo, the snapshots and montages of candidates, and, for `semantic_action` prompts, frames sampled every few seconds (`fast` 3 s, `balanced` 2 s, `max` 1 s). The whole video is never uploaded.
- The API key is read from the environment (`ANTHROPIC_API_KEY` or a signed-in `ant` profile; `GEMINI_API_KEY` or `GOOGLE_API_KEY` for Google models) and is never written to logs or run folders. Stream credentials in URLs are masked in errors and logs.
- Run folders hold snapshots of the people and vehicles involved. Treat them as footage, and delete them when they are no longer needed. The Jobs API deletes uploaded videos when a job ends.

### Limitations

- Depth comes from a monocular model and is unreliable beyond about 50 m. The dashcam collision rule ignores pairs whose depth is saturated, so far-off collisions are not reported in that mode.
- The detector is checked against YOLOv8n on one overpass clip (recall of its car boxes 0.96). It is not yet measured against hand-labelled ground truth, and small or partly hidden vehicles are missed more often.
- The synthetic collision clip tests the rules and trackers, not the detector: its cars are drawings that real detectors do not see. See `eval/README.md` to score your own labelled clips.
- Without a VLM, `semantic_action` prompts cannot be judged: expect unverified generic incidents (people present, interaction or speed activity). Other incidents stay unverified too, so expect more false positives.
- A scan that fails (timeout, rate limit, budget, server error), is dropped from a full queue or is still waiting when the run ends leaves that stretch of video unchecked. A run that finishes prints a warning with the count; after Ctrl+C, see `failed_scans` and `dropped_scans` in `summary.json`.
- The `max` preset is too slow for live sources on a 4 GB GPU.

---

## Jobs API

```bash
uvicorn qwerty.api.server:app --host 127.0.0.1 --port 8000

curl -F "video=@clip.mp4" -F "prompt=car collision" -F "camera=cctv" http://127.0.0.1:8000/jobs
curl http://127.0.0.1:8000/jobs/<job_id>              # queued | running | done | failed
curl http://127.0.0.1:8000/jobs/<job_id>/incidents    # once done
curl -O http://127.0.0.1:8000/jobs/<job_id>/files/summary.json
```

Open `http://127.0.0.1:8000/` for a small web page that submits a search, follows it and shows each incident with its snapshot.

`POST /jobs` takes a `video` file or a `video_url`, plus `prompt` and/or `ref_image`, and optionally `ref_hint`, `zones` (JSON `{"name": [[x,y],[x,y],[x,y]]}`, coordinates 0-1), `preset` and `camera` (`dashcam` or `cctv`). Jobs run one at a time. Uploaded videos must be MP4, MOV, AVI, MKV or WebM files; anything else (playlists, text) is refused.

Set `QWERTY_API_TOKEN` to require `Authorization: Bearer <token>`. Without a token the API only answers requests addressed to `127.0.0.1`, `localhost` or `[::1]`, so a web page cannot reach it by pointing its own domain at your machine; add other names with `create_app(allowed_hosts=[...])`, or set a token to serve any name (for example behind a reverse proxy). At most 4 jobs wait in the queue; further submissions get `429` until one starts. Video URLs are refused unless the app is created with `create_app(allow_url=True)`; enable that only for trusted callers.

---

## Docker

The image runs the `qwerty_search` command line by default. Weights, videos and run folders are mounted at run time; nothing private is baked into the image.

```bash
docker build -t qwerty:latest .

# CLI (GPU; weights and video mounted read-only, results in ./runs)
# yolov8s-world.pt must already be in this folder; a run outside Docker downloads it
docker run --rm --gpus all -v "$PWD/runs:/app/runs" -v "$PWD/yolov8s-world.pt:/app/yolov8s-world.pt:ro" -v "$PWD/clip.mp4:/data/clip.mp4:ro" qwerty:latest --video /data/clip.mp4 --prompt "car collision" --local-only

# API (host side bound to 127.0.0.1; a token is required whenever the port is published)
docker run --rm --gpus all -p 127.0.0.1:8000:8000 -e QWERTY_API_TOKEN -v "$PWD/runs:/app/runs" --entrypoint uvicorn qwerty:latest qwerty.api.server:app --host 0.0.0.0 --port 8000
```

To let the container call the VLM, pass the key from your environment at run time (`-e ANTHROPIC_API_KEY`, or `-e GEMINI_API_KEY` for Google models) or mount a signed-in `ant` profile directory. Never write a key into the Dockerfile or the image.

---

## v1: native tracker and collision tools

> **Live Computer Vision Inference Framework for Automated Anomaly Detection**  
> *February 2026*

QWERTY is a high-performance, real-time autonomous perception framework combining **C++ native engines**, **YOLO object detection**, and **monocular depth estimation** to perform automated anomaly detection, targeting 30 frames per second (1080p video currently runs at about 10 FPS).

The core technical innovation is a **robust trajectory tracking algorithm utilizing historical IoU states**, designed to overcome temporary occlusions, sensor noise, and detection dropouts, reducing track identity switches.

### v1 highlights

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

### v1 architecture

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

### 3. Empirical Stability & Throughput Benchmark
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

### 4. Native C++ Core Benchmark
Test the standalone C++ engine:
```powershell
.\build\qwerty_benchmark.exe
```

### Anomaly Detection Mathematics

#### 1. Historical IoU Affinity Matrix
For active track $T_i$ with sliding history window $H_i = \{ B_i^{(t)}, B_i^{(t-1)}, \dots \}$ and candidate detection $D_j$:
$$\text{IoU}_{\text{hist}}(T_i, D_j) = \max_{k=0}^{K-1} \left( \lambda^k \cdot \text{IoU}(B_i^{(t-k)}, D_j) \right)$$
where $\lambda = 0.88$ is the exponential temporal decay factor.

#### 2. 3D Depth Consistency Cost
$$\text{Score}_{\text{depth}}(T_i, D_j) = \exp\left( -\frac{|Z_{T_i} - Z_{D_j}|}{\sigma_z} \right)$$
$$\text{Affinity}(T_i, D_j) = (1 - w_z) \cdot \text{IoU}_{\text{hist}} + w_z \cdot \text{Score}_{\text{depth}}$$

#### 3. Directional Deceleration (Emergency Braking)
$$a_{\text{brake}} = -\frac{\mathbf{v}_t \cdot \mathbf{a}_t}{\|\mathbf{v}_t\|} > a_{\text{threshold}}$$

#### 4. Time-to-Collision (TTC)
$$\text{TTC} = \frac{Z}{-v_z} < \tau_{\text{safe}} \quad (v_z < 0)$$

---

## Directory Structure

```
qwerty/
├── qwerty/                  # Python package
│   ├── orchestrator.py      # One search run, end to end
│   ├── compiler.py          # Prompt to detection plan
│   ├── video_source.py      # Files, webcams and streams
│   ├── perception.py        # Detector, tracker and depth per frame
│   ├── rules.py, fast_path.py       # Local rules and episodes
│   ├── visual_matcher.py    # Reference photo search
│   ├── semantic_worker.py, semantic_jobs.py, lanes.py   # Background verify and scan
│   ├── vlm_client.py        # The only module that calls a VLM
│   ├── incidents.py         # Merging and reports
│   ├── api/                 # Jobs API and web page
│   ├── models/              # Detectors and depth estimator
│   ├── tracking/            # ByteTrack, ID stitcher, historical-IoU wrapper
│   └── anomaly/, collision/, pipeline/, visualization/  # v1 pipeline
├── src/                     # C++ historical-IoU tracker and anomaly engine
├── scripts/                 # Command line tools, evaluation, v1 scripts
├── eval/                    # Labelled clips and how to score your own
├── tests/
├── Dockerfile
└── requirements.txt, constraints.txt
```

---

## Running Tests

```bash
python -m pytest -q tests -m "not slow and not live"   # no GPU, network or key needed
python -m pytest -q tests -m slow                      # GPU, model weights and assets/realtime.mp4 (not in the repository)
QWERTY_LIVE_API=1 python -m pytest -q tests -m live    # real VLM calls
```
