# QWERTY: Autonomous Vision Framework

**Find incidents in video by describing them in plain words, by showing a reference photo, or
both.**

[![QWERTY demo: a "car collision" search on CCTV footage finds the crash at 6 seconds and its aftermath, both verified, with snapshots and reasons. Click to watch the 4-minute demo.](docs/images/demo-preview.png)](https://www.loom.com/share/fab00ed793204efabefc44b14e91027c)

**[Watch the demo video (about 4 minutes)](https://www.loom.com/share/fab00ed793204efabefc44b14e91027c):**
a live CCTV collision search, a dashcam near miss found by the crash model, and normal driving
where it correctly finds nothing.

QWERTY watches a video file, webcam or stream and reports when and where something happened:
"car collision", "person without a helmet", "someone climbs the fence", or "this van". It works in
two layers:

1. **On every frame, on your machine:** an open-vocabulary detector, a tracker and a monocular
   depth estimate feed fast local rules and a reference-photo matcher.
2. **Only when needed, in the background:** a vision-language model (VLM) reads the prompt,
   describes the reference photo, checks candidates and looks for actions no local rule can
   express.

The frame loop never waits for the VLM. With `--local-only`, no frame leaves the machine.

```bash
python scripts/qwerty_search.py --video clip.mp4 --prompt "car collision" --camera cctv --local-only
```

- **Repository:** <https://github.com/AnsFahad/QWERTY-Autonomous-Vision-Framework>
- **Also inside:** [v1](#v1-native-tracker-and-collision-tools), a C++ historical-IoU tracker with
  its collision tools. It still works, and v2 can use its tracker.

---

## Contents

- [What it does](#what-it-does)
- [Architecture](#architecture)
  - [System overview](#system-overview)
  - [The per-frame loop](#the-per-frame-loop)
  - [From prompt to plan](#from-prompt-to-plan)
  - [Search modes](#search-modes)
  - [Checking a candidate](#checking-a-candidate)
  - [What happens to a candidate](#what-happens-to-a-candidate)
  - [Spend control](#spend-control)
- [Install](#install)
- [Run it](#run-it)
- [Outputs](#outputs)
- [Presets and speed](#presets-and-speed)
- [Configuration](#configuration)
- [Jobs API and web page](#jobs-api-and-web-page)
- [Docker](#docker)
- [Privacy](#privacy)
- [Accuracy and limitations](#accuracy-and-limitations)
- [Scripts](#scripts)
- [Testing](#testing)
- [Project layout](#project-layout)
- [v1: native tracker and collision tools](#v1-native-tracker-and-collision-tools)

---

## What it does

| Area                | What you get                                                                                                                                                                                       |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Plain-word search** | A prompt is compiled into a detection plan: which classes to detect, which rules to run and what to scan for. Offline, keyword rules build the plan instead of the VLM.                          |
| **Local rules**     | Collisions (time-to-collision), objects present or absent, missing worn items such as helmets, people or objects coming close, loitering, sudden speed, zone entry and abandoned objects.          |
| **Photo search**    | `--ref-image` finds one vehicle or person: OpenCLIP compares every tracked object with the photo.                                                                                                  |
| **Action scans**    | Prompts no rule covers ("someone climbs the fence") are answered by sending sampled frames to the VLM in the background.                                                                           |
| **Verification**    | Every candidate goes to the VLM for a second look, unless `--local-only` is set. Rejected candidates are kept apart in `rejected.jsonl`.                                                             |
| **Fails safe**      | No key, timeout, refusal, rate limit or spent budget never loses a candidate: it is kept and labelled `unverified_deterministic_fallback`.                                                          |
| **Two providers**   | The model id picks the provider: ids starting with `gemini` go to Google Gemini, all others to the default provider. Scans can use a cheaper model than verification.                              |
| **Small GPU**        | About 30 frames per second at 1080p on an RTX 3050 Laptop with 4 GB.                                                                                                                                |
| **Ways to run it**  | Command line, an HTTP jobs API with a small web page, or Docker.                                                                                                                                    |

---

## Architecture

### System overview

Everything on the left runs on your machine. The VLM is optional, and only the frames of
candidates and sampled scans ever reach it.

```mermaid
flowchart LR
    user(("Analyst"))

    subgraph machine["Your machine"]
        direction TB
        cli["Command line<br/>qwerty_search.py"]
        api["Jobs API + web page<br/>FastAPI, one job at a time"]
        orch["Orchestrator<br/>one search run"]
        loop["Per-frame loop<br/>detect · track · depth · rules · photo match"]
        lanes["Background lanes<br/>verify · scan"]
        log["Incident log<br/>episodes, merges, reports"]
        cli --> orch
        api --> orch
        orch --> loop
        loop -- "candidates, samples (copied frames)" --> lanes
        lanes -- "verdicts, via a queue" --> loop
        loop --> log
    end

    vlm["VLM client<br/>spend cap · rate limits · fallback model"]
    default[("Default provider")]
    gemini[("Google Gemini")]
    runs[("Run folder in runs/<br/>incidents, snapshots, summary")]

    user -- "prompt, photo, video" --> cli
    user -- "upload" --> api
    lanes --> vlm
    vlm --> default
    vlm --> gemini
    log --> runs
    runs -- "reads results" --> user
```

### The per-frame loop

Nothing in this loop touches the network or waits for a model call. Work for the VLM is copied
and queued; replies come back through a queue that the main thread drains.

```mermaid
flowchart TD
    src["Frame source<br/>file, webcam or stream<br/>exact timestamps, stride"]
    det["YOLO-World detector<br/>vocabulary from the plan"]
    trk["ByteTrack<br/>(or v1 historical-IoU tracker)"]
    depth["Monocular depth<br/>metres per box"]
    rules["Fast rules<br/>geometry, depth and time"]
    ep["Episode tracker<br/>persistence, cooldown"]
    match["OpenCLIP photo matcher"]
    samp["Scan sampler<br/>every 1–3 s, only if the plan asks"]
    q[["Queues to the background lanes"]]
    drain["Drain verdict queue"]
    log["Incident log"]

    src --> det --> trk --> depth
    depth --> rules --> ep -- candidate --> q
    depth --> match -- candidate --> q
    src --> samp -- frame sample --> q
    drain --> log
    ep -- "no VLM: unverified" --> log
```

### From prompt to plan

```mermaid
flowchart LR
    p["Prompt<br/>'car collision'"]
    has{"VLM available?"}
    llm["VLM compiler<br/>structured output"]
    kw["Keyword rules<br/>(offline fallback)"]
    plan["Detection plan<br/>classes · rules · zones · scan question"]
    check["Validation<br/>zones the prompt needs must be given"]

    p --> has
    has -- yes --> llm --> check
    has -- "no, or the call failed" --> kw --> check
    check --> plan
```

`plan.json` in each run folder records the plan and whether it came from the VLM or the keyword
fallback.

### Search modes

```mermaid
flowchart TD
    in["Prompt and/or reference photo"]
    in --> r{"What does it ask for?"}
    r -- "something a local rule covers" --> fast["fast_rule<br/>collision_ttc · object_presence · object_absence ·<br/>missing_attribute · proximity_interaction · dwell_time ·<br/>rapid_velocity_spike · zone_entry · abandoned_object"]
    r -- "--ref-image" --> vis["visual_match<br/>OpenCLIP similarity on tracks (--sim-threshold)"]
    r -- "an action no rule covers" --> sem["semantic_action<br/>sampled frames to the scan lane"]
    fast --> cand["Candidates"]
    vis --> cand
    sem --> cand
```

| Mode              | Triggered by                                                   | What decides                                                |
| ----------------- | -------------------------------------------------------------- | ----------------------------------------------------------- |
| `fast_rule`       | prompts the local rules cover                                  | geometry, depth and time on every frame                     |
| `visual_match`    | `--ref-image`                                                  | OpenCLIP similarity on tracked objects (`--sim-threshold`)  |
| `semantic_action` | prompts no rule covers ("someone climbs the fence")            | sampled clips sent to the VLM scan lane                     |

`--camera dashcam` (default) uses time-to-collision from the moving camera; `--camera cctv` uses a
fixed-camera rule that ignores vehicles that only overlap on screen.

### Checking a candidate

```mermaid
sequenceDiagram
    autonumber
    participant F as Per-frame loop
    participant Q as Verify lane (thread)
    participant V as VLM client
    participant P as Provider

    F->>F: rule or photo match fires
    F->>Q: enqueue candidate + copied snapshot/montage
    Note over F: keeps processing frames
    Q->>V: verify(candidate)
    V->>V: reserve worst-case cost, take a rate-limit slot
    V->>P: structured request
    alt answer
        P-->>V: verdict + reason
    else rate limit, server error or timeout
        V->>P: ask the fallback model once<br/>(within the remaining time)
        P-->>V: verdict, or error
    end
    V-->>Q: result (or failure reason)
    Q-->>F: result through the reply queue
    F->>F: confirmed → incident log<br/>rejected → rejected.jsonl<br/>failed → unverified incident
```

### What happens to a candidate

```mermaid
stateDiagram-v2
    [*] --> Candidate
    Candidate --> Queued: VLM allowed
    Candidate --> Unverified: --local-only
    Queued --> Verified: VLM says yes
    Queued --> Rejected: VLM says no
    Queued --> Unverified: timeout, refusal, cut-off, invalid output, rate limit, budget
    Verified --> [*]: vlm_verified incident
    Unverified --> [*]: unverified_deterministic_fallback incident
    Rejected --> [*]: rejected.jsonl
```

With `--no-verify`, rejected candidates are reported as incidents too.

### Spend control

```mermaid
flowchart LR
    call["Next VLM call"] --> res{"Worst-case cost fits<br/>the run's cap?"}
    res -- no --> skip["Not sent<br/>candidate stays unverified"]
    res -- yes --> lane{"Scan lane?"}
    lane -- yes --> half{"Scans under half<br/>the cap, and under<br/>18 calls/min?"}
    lane -- no --> rate{"A slot free within the limit<br/>of 12 calls/min?<br/>(verify waits up to 30 s)"}
    half -- no --> drop["Scan skipped<br/>(counted in summary.json)"]
    half -- yes --> send["Send"]
    rate -- yes --> send
    rate -- no --> skip
    send --> settle["Actual tokens charged,<br/>reservation released"]
```

The VLM has four lanes: `compile` (read the prompt, once per run), `classify` (describe the
reference photo), `verify` (check candidates) and `scan` (semantic actions). The cap
(`--budget-usd`, default $2.00) is checked before every call against the worst case for its
tokens, including a second attempt on a fallback model, so a run stays within it. Scans may spend
at most half the cap, so verification always has budget left.

---

## Install

Needs Python 3.10 to 3.12, git and, for real-time speed, an NVIDIA GPU with CUDA.

```bash
# GPU builds of PyTorch first (CUDA 12.1), then the rest
pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1 torchvision==0.20.1
pip install -c constraints.txt -r requirements.txt
```

Model weights are downloaded on first use.

To check or scan with a VLM, set a key in the environment: `ANTHROPIC_API_KEY` (or a signed-in
`ant` profile) for the default provider, or `GEMINI_API_KEY` / `GOOGLE_API_KEY` for Google.
Without one, use `--local-only`.

The C++ engine is only needed for the v1 tools and `--tracker historical_iou` (without it, a
Python fallback is used). Building it needs a C++17 compiler; `build_cpp.ps1` expects MSYS2 UCRT64
GCC:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_cpp.ps1
# or: cmake -B build -G "MinGW Makefiles"; cmake --build build --config Release
```

---

## Run it

```bash
# offline: no frame leaves the machine
python scripts/qwerty_search.py --video clip.mp4 --prompt "car collision" --camera cctv --local-only

# find one vehicle or person from a photo
python scripts/qwerty_search.py --video clip.mp4 --ref-image van.png --ref-hint "dark van"

# zones in 0-1 coordinates, with VLM verification and a spend cap
python scripts/qwerty_search.py --video rtsp://camera/stream --prompt "person enters the loading bay" \
    --zone "loading bay=0.1,0.5;0.6,0.5;0.6,1;0.1,1" --budget-usd 1

# Google Gemini, with a second model for when the first is out of quota
python scripts/qwerty_search.py --video clip.mp4 --prompt "a fight" --camera cctv \
    --model gemini-3.5-flash-lite --fallback-model gemini-3.7-flash
```

| Ask                                    | Mode              | Decided by                         |
| -------------------------------------- | ----------------- | ---------------------------------- |
| _car collision_                        | `fast_rule`       | time-to-collision on tracks        |
| _person without a helmet_              | `fast_rule`       | missing worn item on a person      |
| _someone loiters by the gate_          | `fast_rule`       | dwell time                         |
| _a bag left behind_                    | `fast_rule`       | abandoned object                   |
| `--ref-image van.png`                  | `visual_match`    | OpenCLIP similarity                |
| _someone climbs the fence_ / _a fight_ | `semantic_action` | VLM scan of sampled frames         |

---

## Outputs

Each run writes a folder under `runs/` (or `--out`):

| File                              | Contents                                                                                                                                       |
| --------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `incidents.json`, `incidents.csv` | one record per incident: mode, type, start and end time, track IDs, confidence, verification status, VLM reason                                |
| `incidents.jsonl`                 | the same records, appended as soon as each incident closes (useful on live streams)                                                            |
| `snapshots/`, `montages/`         | the boxed frames and contact sheets each incident was judged on                                                                                |
| `rejected.jsonl`                  | candidates the VLM rejected                                                                                                                    |
| `plan.json`                       | how the prompt was compiled into classes, rules and scans                                                                                      |
| `summary.json`                    | frame counts, FPS, per-stage timings (`stage_ms` p50/p95), VLM calls and spend per lane, unanswered scans (`failed_scans`, `dropped_scans`)    |
| `vlm_calls.jsonl`                 | one line per VLM call: lane, model, tokens, cost, latency, stop reason; never the frames or the key                                            |

`--save-video out.mp4` adds an annotated copy; `--display` shows it live.

---

## Presets and speed

Measured on an RTX 3050 Laptop GPU (4 GB) with a 1080p clip, `--local-only`, headless:

| Preset               | Detector                                          | FPS  | Scan sampling | Use                                                                |
| -------------------- | ------------------------------------------------- | ---- | ------------- | ------------------------------------------------------------------ |
| `fast`               | YOLO-World S at 480 px                            | 28.5 | every 3 s     | live streams on small GPUs                                         |
| `balanced` (default) | YOLO-World S at 640 px                            | 30.0 | every 2 s     | general use                                                        |
| `max`                | YOLO-World L v2 at 1280 px, OpenCLIP ViT-L-14     | 10.9 | every 1 s     | recorded files only (`--allow-slow` to force it on a live source)  |

Perception takes about 25 ms per frame at p50 on `balanced` and `fast`, and 83 ms on `max`.

---

## Configuration

Environment variables (keys are read only from the environment and never written to logs or run
folders):

| Variable                     | Default             | Purpose                                                              |
| ---------------------------- | ------------------- | -------------------------------------------------------------------- |
| `ANTHROPIC_API_KEY`          | (none)              | Key for the default provider (or sign in with `ant auth login`)      |
| `GEMINI_API_KEY`             | (none)              | Key for Google Gemini models (`GOOGLE_API_KEY` also works)           |
| `QWERTY_VLM_MODEL`           | default model       | VLM model id; an id starting with `gemini` selects Google            |
| `QWERTY_VLM_FALLBACK_MODEL`  | (none)              | Asked once when the first model is rate-limited, down or times out   |
| `QWERTY_API_TOKEN`           | (none)              | Bearer token for the jobs API; without it, only localhost is served  |
| `QWERTY_CRASH_MODEL`         | on                  | `0` uses the collision rule even when the dashcam crash model is installed |
| `QWERTY_CRASH_WEIGHTS`       | `models_cache/crash_badas_open.safetensors` | Crash model weights file                     |

Main command-line options of `scripts/qwerty_search.py`:

| Option                                       | Purpose                                                           |
| -------------------------------------------- | ----------------------------------------------------------------- |
| `--video`                                    | file path, camera index, or `rtsp://` / `http(s)://` URL          |
| `--prompt`, `--ref-image`, `--ref-hint`      | what to look for: words, a photo, or both                         |
| `--zone NAME=x,y;x,y;x,y`                    | named polygon in 0-1 coordinates (repeatable)                     |
| `--camera dashcam\|cctv`                     | moving or fixed camera (default `dashcam`)                        |
| `--preset fast\|balanced\|max`               | speed against accuracy                                            |
| `--tracker bytetrack\|historical_iou`        | tracker (v1 C++ tracker on request)                               |
| `--model`, `--scan-model`, `--fallback-model`| VLM model ids per lane                                            |
| `--budget-usd`                               | spend cap for the run (default 2.00)                              |
| `--local-only`                               | never call the VLM                                                |
| `--no-verify`                                | keep candidates the VLM rejects                                   |
| `--sim-threshold`, `--process-fps`           | photo-match threshold, frames processed per second                |
| `--device cuda\|cpu`, `--max-frames`         | hardware, stop early                                              |
| `--save-video`, `--display`, `--out`         | annotated copy, live window, output folder                        |

Budget, rate limits and fallbacks work the same on both providers. Google calls are priced at the
paid rates in `qwerty/vlm_client.py` (the rates after the 2026 promotion ends); free-tier calls are
counted at those rates too, so the cap errs high. An unknown model id is priced at the most
expensive row. Free-tier request limits are low and per model: calls over the limit come back
rate-limited, and their candidates stay unverified.

---

## Jobs API and web page

```bash
uvicorn qwerty.api.server:app --host 127.0.0.1 --port 8000

curl -F "video=@clip.mp4" -F "prompt=car collision" -F "camera=cctv" http://127.0.0.1:8000/jobs
curl http://127.0.0.1:8000/jobs/<job_id>              # queued | running | done | failed
curl http://127.0.0.1:8000/jobs/<job_id>/incidents    # once done
curl -O http://127.0.0.1:8000/jobs/<job_id>/files/summary.json
```

Open `http://127.0.0.1:8000/` for a small web page that submits a search, follows it and shows
each incident on a timeline with its snapshot.

```mermaid
stateDiagram-v2
    [*] --> queued: POST /jobs (at most 4 waiting, else 429)
    queued --> running: worker free (one job at a time)
    running --> done: incidents and files ready
    running --> failed: error message kept
    done --> [*]: uploaded video deleted
    failed --> [*]: uploaded video deleted
```

| Route                               | Purpose                                                     |
| ----------------------------------- | ----------------------------------------------------------- |
| `GET /`                             | web page                                                    |
| `POST /jobs`                        | submit a search                                             |
| `GET /jobs/<id>`                    | job state                                                   |
| `GET /jobs/<id>/incidents`          | incidents, once done                                        |
| `GET /jobs/<id>/files/<name>`       | a file from the run folder (paths cannot leave it)          |

`POST /jobs` takes a `video` file or a `video_url`, plus `prompt` and/or `ref_image`, and
optionally `ref_hint`, `zones` (JSON `{"name": [[x,y],[x,y],[x,y]]}`, coordinates 0-1), `preset`
and `camera` (`dashcam` or `cctv`). Uploaded videos must be MP4, MOV, AVI, MKV or WebM files;
anything else (playlists, text) is refused.

Set `QWERTY_API_TOKEN` to require `Authorization: Bearer <token>`. Without a token the API only
answers requests addressed to `127.0.0.1`, `localhost` or `[::1]`, so a web page cannot reach it
by pointing its own domain at your machine; add other names with `create_app(allowed_hosts=[...])`,
or set a token to serve any name (for example behind a reverse proxy). Video URLs are refused
unless the app is created with `create_app(allow_url=True)`; enable that only for trusted callers.

---

## Docker

The image runs the `qwerty_search` command line by default. Weights, videos and run folders are
mounted at run time; nothing private is baked into the image.

```bash
docker build -t qwerty:latest .

# CLI (GPU; weights and video mounted read-only, results in ./runs)
# yolov8s-world.pt must already be in this folder; a run outside Docker downloads it
docker run --rm --gpus all -v "$PWD/runs:/app/runs" -v "$PWD/yolov8s-world.pt:/app/yolov8s-world.pt:ro" \
    -v "$PWD/clip.mp4:/data/clip.mp4:ro" qwerty:latest --video /data/clip.mp4 --prompt "car collision" --local-only

# API (host side bound to 127.0.0.1; a token is required whenever the port is published)
docker run --rm --gpus all -p 127.0.0.1:8000:8000 -e QWERTY_API_TOKEN -v "$PWD/runs:/app/runs" \
    --entrypoint uvicorn qwerty:latest qwerty.api.server:app --host 0.0.0.0 --port 8000
```

To let the container call the VLM, pass the key from your environment at run time
(`-e ANTHROPIC_API_KEY`, or `-e GEMINI_API_KEY` for Google models) or mount a signed-in `ant`
profile directory. Never write a key into the Dockerfile or the image.

---

## Privacy

```mermaid
flowchart LR
    v["Video"] --> local{"--local-only?"}
    local -- yes --> stay["Every frame stays on the machine<br/>incidents reported unverified"]
    local -- no --> what["Sent to the VLM:<br/>prompt · reference photo ·<br/>candidate snapshots and montages ·<br/>scan samples (semantic_action only)"]
    what --> never["Never sent:<br/>the whole video · the API key"]
```

- `--local-only` keeps every frame on the machine; presets and rules work the same.
- Otherwise the VLM receives the prompt, the reference photo, the snapshots and montages of
  candidates, and, for `semantic_action` prompts, frames sampled every few seconds. The whole
  video is never uploaded.
- Stream credentials in URLs are masked in errors and logs.
- Run folders hold snapshots of the people and vehicles involved. Treat them as footage, and
  delete them when they are no longer needed. The jobs API deletes uploaded videos when a job
  ends.
- On Google's free tier, the content you send may be used to improve Google's products and may
  be read by human reviewers. Send only clips you are allowed to share; use a paid key or
  `--local-only` for real footage. In the EEA, Switzerland and the UK, Google allows only paid
  keys for apps that serve users.

---

## Accuracy and limitations

Measured on a local benchmark of public clips (20 dashcam clips, 15 with a crash or near miss; 8
fixed-camera clips of fights, theft, a road accident and normal scenes):

| Setting                                                    | Precision     | Recall        | Notes                                                    |
| ---------------------------------------------------------- | ------------- | ------------- | -------------------------------------------------------- |
| Fixed camera (CCTV), `balanced`, Gemini verification       | 0.85 by alert | 6 of 6        | one false alarm on a normal clip; some events end late   |
| Dashcam, `max`, `--local-only`, "car collision"            | 0.09          | 4 of 15       | close to chance; 3 of 5 normal clips raised an alert     |
| Dashcam, VLM scan only, "a car collision or near miss"     | –             | 0 of 15       | every crash window was answered "no"                     |

**Dashcam collision search is not reliable yet.** The table above was measured with the collision
rule, which does not track the camera car, so it cannot see a crash into it. Install the crash model
below for dashcam video, and check every alarm yourself.

QWERTY searches recorded footage after the fact. It is not a certified driver-assistance or
collision-warning system; do not use it to make driving decisions.

### Dashcam crash model

[BADAS-Open](https://huggingface.co/nexar-ai/BADAS-Open) scores two-second windows of dashcam video
for crash risk. Once installed, it replaces the collision rule in dashcam collision searches; fixed
cameras (`--camera cctv`) keep the rule. It finds crashes that involve the camera car, which the collision rule mostly
misses, but **both raise far too many false alarms to be left unattended**. Treat every alarm as
something to look at, not as a finding.

| Test footage                                      | Measure                | Collision rule | Crash model   |
| ------------------------------------------------- | ---------------------- | -------------- | ------------- |
| Normal US driving (BDD100K, 50 clips, 33 min)     | false alarms per hour  | 458            | 89            |
| Crashes in Taiwan (DAD, 165 clips)                | recall                 | 0.62           | 0.36          |
| DAD crashes that involve the camera car (13)      | recall                 | 0.38           | 1.00          |
| Nexar test clips (120 crash, 120 normal)          | recall                 | 0.87           | 0.79          |
| Nexar test clips (120 crash, 120 normal)          | false alarms per hour  | 173            | 108           |

Alarms are counted as the app reports them, joined when less than 3 s apart. Busy traffic can keep
the score high for minutes, so a window raises an alarm only when it rises clearly above the usual
level of the last 20 s (`threshold` 0.95 and `baseline_sec` 20 in `CrashModelConfig`). This favours
crashes that involve the camera car: the model misses most crashes between other cars. A lower
threshold finds more of them and raises more false alarms (0.8 with no baseline: recall 0.61 on DAD,
174 false alarms per hour on normal driving). These settings were chosen partly on the same clips, so
expect somewhat worse results on your own footage. The clips are short, so a detector that fires often
also hits some crashes by luck. The model uses about 1.2 GB of GPU memory.

```bash
pip install -r requirements-crash.txt
python scripts/fetch_crash_model.py     # 4 GB download; accept the model's terms on Hugging Face first
python scripts/qwerty_search.py --video drive.mp4 --camera dashcam --prompt "car collision" --local-only
```

If the model is not installed or cannot run, the collision rule is used and the run prints a warning.
Set `QWERTY_CRASH_MODEL=0` to use the rule anyway.

With VLM checking on, the VLM can reject a correct crash-model alarm when the impact itself is not
clear in the frames it sees. Use `--local-only` or `--no-verify` to keep every alarm; rejected ones
are listed in `rejected.jsonl` in the run folder.

Credits: BADAS-Open, © Nexar, Apache License 2.0; V-JEPA 2 encoder, © Meta Platforms, MIT License.
Evaluated with the Nexar dataset: Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset."
Hugging Face, 2025, <https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction>.

### Other limitations

- Depth comes from a monocular model and is unreliable beyond about 50 m. The dashcam collision
  rule ignores pairs whose depth is saturated, so far-off collisions are not reported in that
  mode.
- The detector is not yet measured against hand-labelled boxes; small or partly hidden vehicles
  are missed more often.
- The synthetic collision clip tests the rules and trackers, not the detector: its cars are
  drawings that real detectors do not see. See [eval/README.md](eval/README.md) to score your own
  labelled clips.
- Without a VLM, `semantic_action` prompts cannot be judged: expect unverified generic incidents
  (people present, interaction or speed activity), and more false positives overall.
- A scan that fails, is dropped from a full queue or is still waiting when the run ends leaves
  that stretch of video unchecked. The run prints a warning with the count; see `failed_scans`
  and `dropped_scans` in `summary.json`. Recorded files keep up to 100 waiting scans and wait for
  each one, so they are dropped only on live sources or very long files; a 30 s clip takes about
  1–2 minutes with scans on.
- Free-tier Gemini quotas are counted per model and per day. When a model's quota is used up,
  every call to it is refused until the reset; switch to another model or use a paid key.
- The `max` preset is too slow for live sources on a 4 GB GPU.

---

## Scripts

| Script                                   | Purpose                                                                   |
| ---------------------------------------- | ------------------------------------------------------------------------- |
| `scripts/qwerty_search.py`               | v2 incident search (command line)                                         |
| `scripts/evaluate.py`                    | Score a run against labelled events: precision, recall, F1, time error    |
| `scripts/make_eval_clips.py`             | Write the synthetic collision clip and its ground truth                   |
| `scripts/fetch_crash_model.py`           | Download and install the dashcam crash model                              |
| `scripts/build_cpp.ps1`                  | Build the C++ core (MSYS2 UCRT64 GCC)                                     |
| `scripts/detect_collisions.py`           | v1: car-to-car collision timestamps                                       |
| `scripts/run_live.py`                    | v1: live inference with the HUD                                           |
| `scripts/benchmark_stability.py`         | v1: tracker stability benchmark                                           |
| `scripts/generate_synthetic_stream.py`   | v1: synthetic highway stream                                              |

```bash
python scripts/evaluate.py --gt eval/synthetic_collision.json --run runs/<run folder>
```

---

## Testing

```mermaid
flowchart LR
    unit["Default suite<br/>no GPU, network or key"] --> slow["Slow suite<br/>GPU, model weights, real video"]
    slow --> live["Live suite<br/>real VLM calls"]
```

```bash
python -m pytest -q tests -m "not slow and not live"   # no GPU, network or key needed
python -m pytest -q tests -m slow                      # GPU, model weights and a 1080p test video (not in the repository)
QWERTY_LIVE_API=1 python -m pytest -q tests -m live    # real VLM calls
```

The default suite covers the rules, trackers, compiler fallback, budget and rate limits, every VLM
failure path and the jobs API's input checks.

---

## Project layout

```
qwerty/
├── qwerty/                  Python package
│   ├── orchestrator.py      One search run, end to end
│   ├── compiler.py          Prompt to detection plan (VLM or keyword fallback)
│   ├── guardrails.py        Episode tracker: persistence, depth sanity, cooldown
│   ├── video_source.py      Files, webcams and streams, exact timestamps
│   ├── perception.py        Detector, tracker and depth per frame
│   ├── rules.py             Local rules
│   ├── fast_path.py         Episodes and frame strips for candidates
│   ├── visual_matcher.py    Reference photo search (OpenCLIP)
│   ├── lanes.py             Verify and scan queues
│   ├── semantic_jobs.py     Scan gating, jobs and verdict mapping
│   ├── semantic_worker.py   Background verify and scan threads
│   ├── montage.py           Timestamped contact sheets
│   ├── vlm_client.py        The only module that calls a VLM
│   ├── incidents.py         Merging and reports
│   ├── schemas.py, config.py
│   ├── api/                 Jobs API and web page
│   ├── models/              Detectors and depth estimator
│   ├── tracking/            ByteTrack, ID stitcher, historical-IoU wrapper
│   └── anomaly/, collision/, pipeline/, visualization/   v1 pipeline
├── src/                     C++ historical-IoU tracker and anomaly engine
├── scripts/                 Command line tools, evaluation, v1 scripts
├── eval/                    Labelled clips and how to score your own
├── tests/
├── Dockerfile
└── requirements.txt, constraints.txt
```

---

## v1: native tracker and collision tools

> **Live Computer Vision Inference Framework for Automated Anomaly Detection**
> _February 2026_

v1 combines a **C++ native core**, **YOLO object detection** and **monocular depth estimation**
for automated anomaly detection (1080p video runs at about 10 FPS). Its core idea is a
**trajectory tracker that uses historical IoU states** to ride out temporary occlusions, sensor
noise and detection dropouts.

```mermaid
flowchart TD
    VideoInput["Live video / camera / synthetic feed"] --> Ingestion["Frame ingestion and scaling"]

    subgraph PerceptionEngine ["Perception"]
        Ingestion --> YOLO["YOLO detector (CUDA / FP16)"]
        Ingestion --> Depth["Monocular depth (Z map)"]
        YOLO --> Fusion["2D/3D fusion (X, Y, Z metres)"]
        Depth --> Fusion
    end

    subgraph NativeCore ["C++ core (qwerty_core.dll, via ctypes)"]
        Fusion --> HistIoU["Historical IoU tracker"]
        HistIoU --> Kinematics["3D kinematics (v, a) and stability score"]
        Kinematics --> Anomaly["Anomaly engine"]
    end

    Anomaly --> HUD["HUD: brackets, range, trails, depth heatmap, alert banners"]
```

| Anomaly                       | Test                                                                                   |
| ----------------------------- | -------------------------------------------------------------------------------------- |
| Emergency braking             | $-\frac{\mathbf{v} \cdot \mathbf{a}}{\lVert\mathbf{v}\rVert} > a_{\text{threshold}}$    |
| Erratic swerving              | heading change $\Delta \theta > \theta_{\text{threshold}}$ from the motion corridor    |
| Time-to-collision hazard      | $\text{TTC} = Z / -v_z < \tau_{\text{safe}}$                                           |
| Restricted zone intrusion     | ray-casting point-in-polygon                                                           |
| Stationary obstacle           | stalled vehicle in an active roadway                                                   |

The C++ core takes under 0.2 ms per frame and falls back to Python when the library is missing.

### Car-to-car collision timestamps

```powershell
python scripts\detect_collisions.py --video path\to\crash_video.mp4 --output-json collisions.json
python scripts\detect_collisions.py --video synthetic --output-json collisions.json
python scripts\detect_collisions.py --video 0      # webcam
```

```
Event   | Cars Involved    | Start Time   | Peak Impact  | End Time     | Duration  | Speed
------------------------------------------------------------------------------------------
#1      | Car #1 <-> #8    | 00:04.600    | 00:09.333    | 00:09.567    | 4.97s     | 90.1 km/h
```

### Live inference

```powershell
python scripts\run_live.py --source synthetic   # or --source 0, or a video path
```

Options: `--source`, `--device cuda|cpu`, `--model` (default `yolov8n.pt`), `--save out.mp4`,
`--no-display`.

### Stability benchmark

```powershell
python scripts\benchmark_stability.py
.\build\qwerty_benchmark.exe        # standalone C++ engine
```

500 synthetic frames, 8 vehicles, 15% dropout occlusions:

| Metric                       | Baseline (single-step IoU) | QWERTY (historical IoU) |
| ---------------------------- | -------------------------- | ----------------------- |
| Track identity switches      | 386                        | 290                     |
| True anomalies detected      | 18                         | 11                      |
| Spurious anomaly alarms      | 2388                       | 941                     |

**What this does and does not show.** The simulation is synthetic, and the 60% drop in false
alarms belongs to the whole stack (stability gating, smoothing, longer track lifetime), not to
historical IoU alone. QWERTY also detects fewer true anomaly frames here (11 vs 18). Cutting the
history window from 15 frames to 1 leaves false alarms about the same, while ID switches rise:

| Random seed | False alarms (history 15 / 1) | ID switches (history 15 / 1) |
| ----------- | ----------------------------- | ---------------------------- |
| 42          | 941 / 928                     | 290 / 337                    |
| 1           | 870 / 860                     | 313 / 402                    |
| 7           | 888 / 866                     | 315 / 390                    |

### Tracker mathematics

Historical IoU affinity, for track $T_i$ with history $H_i = \{ B_i^{(t)}, B_i^{(t-1)}, \dots \}$
and detection $D_j$, with decay $\lambda = 0.88$:

$$\text{IoU}_{\text{hist}}(T_i, D_j) = \max_{k=0}^{K-1} \left( \lambda^k \cdot \text{IoU}(B_i^{(t-k)}, D_j) \right)$$

Depth consistency and the combined affinity:

$$\text{Score}_{\text{depth}}(T_i, D_j) = \exp\left( -\frac{|Z_{T_i} - Z_{D_j}|}{\sigma_z} \right), \qquad \text{Affinity} = (1 - w_z) \cdot \text{IoU}_{\text{hist}} + w_z \cdot \text{Score}_{\text{depth}}$$
