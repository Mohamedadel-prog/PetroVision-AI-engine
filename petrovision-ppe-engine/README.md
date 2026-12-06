<div align="center">

<!-- 🔥 DYNAMIC HEADER BANNER 🔥 -->
<img src="https://capsule-render.vercel.app/api?type=waving&color=005571&height=250&section=header&text=PetroVision%20360&fontSize=70&fontAlignY=35&desc=PPE%20Detection%20Engine%20%7C%20Live%20&%20Recorded%20Video&descAlignY=55&descSize=22&fontColor=ffffff&animation=twinkling" width="100%">

<br><br>

<h3 align="center">Total Compliance in Milliseconds ⚡</h3>
<b>🦺👷 AI-powered personal protective equipment monitoring — live and on recorded video</b>
<b>Detect workers · Track identities · Verify helmets and vests · Surface violations</b>
 


 



<br><br>

<!-- 🌟 CORE METRICS BADGES 🌟 -->
<p align="center">
  <img src="https://img.shields.io/badge/SYSTEM-PPE_MICROSERVICE-005571?style=for-the-badge" />
  <img src="https://img.shields.io/badge/MODELS-RT--DETR_%26_CLIP-EE4C2C?style=for-the-badge" />
  <img src="https://img.shields.io/badge/AI_PROCESSING-30+_FPS-4c1?style=for-the-badge" />
  <img src="https://img.shields.io/badge/LATENCY-%3C_100_MS-e05d44?style=for-the-badge" />
  <img src="https://img.shields.io/badge/STREAMING-WEBSOCKETS-blueviolet?style=for-the-badge" />
</p>

<!-- 🛠️ TECH STACK BADGES 🛠️ -->
<p align="center">
  <img alt="Python 3.10" src="https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/API-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img alt="OpenCV" src="https://img.shields.io/badge/Vision-OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white">
  <img alt="Docker" src="https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white" />
</p>

<!-- 🔗 QUICK NAVIGATION LINKS 🔗 -->
<p align="center">
  <kbd> <a href="#-live-demo">Live Demo</a> </kbd> &nbsp;•&nbsp;
  <kbd> <a href="#-features">Features</a> </kbd> &nbsp;•&nbsp;
  <kbd> <a href="#-api-reference">API Reference</a> </kbd> &nbsp;•&nbsp;
  <kbd> <a href="#-technology-stack">Tech Stack</a> </kbd>
</p>

[![Architect](https://img.shields.io/badge/Architect-Mohamed_Salama-blue?style=flat-square&logo=github)](https://github.com/m7hamedsalama)
[![Status](https://img.shields.io/badge/Status-Production_Ready-success?style=flat-square)]()

<br>

<!-- 🔥 SLEEK DEMO PLACEHOLDER 🔥 -->
<p align="center">
  <!-- Terminal Typing Animation -->
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&pause=1000&color=005571&center=true&vCenter=true&width=800&height=40&lines=Initializing+WebSocket+Stream...;Connecting+to+HPC+Cluster...;Running+RT-DETR+%2B+CLIP+Inference...;Zero-Latency+Rendering+Active+⚡" alt="Typing SVG" />
  <br>
  <!-- Cyberpunk/Dark Placeholder Image -->
  <a href="#-live-demo">
    <img src="https://placehold.co/850x450/09090b/00ffaa/png?text=►+PRESS+PLAY\n\nLive+WebSocket+Stream+Demo\nRT-DETR+%2B+CLIP+in+Action&font=Montserrat" width="850" style="border-radius: 12px; box-shadow: 0 8px 24px rgba(0, 85, 113, 0.4); border: 1px solid #005571;">
  </a>
</p>
<i>From live camera streams to recorded-video analysis — one API and one unified engine.</i>

</div>

---

---

## 🎬 Live Demo

### Victoris × PetroVision AI

https://github.com/user-attachments/assets/d9fa3b29-8fd0-4d6a-8507-ad8b4828478a

▶️ **[Open the original MP4 file](./assets/victoris-demo.mp4)** · 960 × 686 · 12 FPS

### PPE Detection Preview

![PPE detection preview showing green tracking boxes for compliant workers and red boxes for violations](./assets/ppe-live-preview.jpg)

The example shows a separate tracking ID for each worker, **PASS** when a helmet and vest are detected, and **VIOLATION** when required PPE is missing. This image illustrates the output overlay; it is not a model-performance measurement.

---

## ✨ Features

| Area | What the engine provides |
|---|---|
| 👷 Person detection | A compact YOLO model detects people, while ByteTrack follows each worker across frames. |
| 🪖 Helmet checks | RT-DETR detects the `helmet` class and associates it with a worker's head region. |
| 🦺 High-visibility vest checks | RT-DETR proposes the `hi_vis` class, then CLIP checks whether the crop looks like a reflective vest rather than an ordinary shirt. |
| 🧭 PPE-to-worker association | Equipment detections are associated with workers using head and torso regions derived from each person box. |
| 📉 Temporal stability | Worker boxes are smoothed across frames; live PPE states use a bounded voting window. |
| 🎥 Recorded-video analysis | Upload a video over REST and receive worker statistics plus a URL for the annotated output video. |
| 🔴 Live streaming | Send JPEG frames over WebSocket and receive the processed image and worker status. |
| 🖥️ Visual overlays | Draw worker boxes, PASS / VIOLATION labels, and a HUD with compliant and violation counts. |
| ⚡ Automatic device selection | Use CUDA when available; otherwise run on CPU. |
| 📦 ONNX export | An optional script exports the RT-DETR PPE weights to ONNX with dynamic image dimensions. |

> **Note:** This tool assists safety monitoring and analysis. It is not a replacement for a safety officer or certified safety systems.

---

## 🧠 How It Works

```mermaid
flowchart LR
    A["📷 Camera frame<br/>or video file"] --> B["👷 YOLOv8n<br/>person detection"]
    B --> C["🧭 ByteTrack<br/>worker tracking"]
    A --> D["🔎 RT-DETR<br/>helmet and hi_vis"]
    C --> E["📐 Associate PPE<br/>with worker regions"]
    D --> E
    E --> F["🪖 Helmet result<br/>class and location"]
    E --> G["🦺 CLIP<br/>vest verification"]
    F --> H["📊 State smoothing<br/>PASS or VIOLATION"]
    G --> H
    H --> I["🖼️ Annotated frame<br/>+ JSON statistics"]
    I --> J["🌐 REST video<br/>or WebSocket stream"]

    classDef source fill:#102A43,color:#FFFFFF,stroke:#38BDF8,stroke-width:2px
    classDef vision fill:#1E293B,color:#FFFFFF,stroke:#A78BFA,stroke-width:2px
    classDef verify fill:#3B2F11,color:#FFFFFF,stroke:#FBBF24,stroke-width:2px
    classDef output fill:#12372A,color:#FFFFFF,stroke:#34D399,stroke-width:2px
    class A,J source
    class B,C,D,E vision
    class F,G verify
    class H,I output
```

### Decision Pipeline

1. YOLOv8n detects people, and ByteTrack follows them across frames and assigns a `track_id`.
2. RT-DETR detects PPE in the frame. The engine expects the model class names `helmet` and `hi_vis`.
3. The engine associates each PPE detection with a worker by its center point and regions relative to the person box: the head region extends to about **35%** of the worker's height, the torso spans about **20% to 85%**, and the horizontal association margin is about **25%** of the box width.
4. A helmet or vest candidate must have a confidence of at least **0.40**. Helmet status depends on the detected class and position. A vest candidate is additionally compared by CLIP against descriptions of a reflective vest and an ordinary shirt.
5. For live streaming, PPE states use a window of up to **15 frames**. The voting threshold is **60%** of the current window length, rounded down, with at least one positive frame required during warm-up. CLIP checks vest crops about every **30 frames** and caches the result for the tracked worker.
6. For recorded video, observations are accumulated per track ID. Tracks seen in fewer than **50 frames** are excluded from final statistics. Each PPE item must be present in at least half of a track's observed frames for the worker to pass.
7. The engine draws the results on each frame, then returns them over WebSocket or writes them to the processed video.

**Important:** These thresholds are hard-coded in the engine and are not API settings. A tracking ID is temporary within a processing session; it is not a persistent personal identity.

---

## 🧰 Technology Stack

| Component | Role |
|---|---|
| **FastAPI + Uvicorn** | HTTP and WebSocket API and application server. |
| **Ultralytics YOLOv8n** | Person detection. |
| **ByteTrack** | Person tracking across frames. |
| **RT-DETR** | Helmet and vest detection using the project PPE weights. |
| **CLIP — `openai/clip-vit-base-patch32`** | Semantic verification of candidate vest crops. |
| **OpenCV + NumPy** | Video and frame I/O, drawing, and image/video encoding. |
| **PyTorch** | Model execution on CPU or CUDA. |

---

## 📁 Project Structure

```text
petrovision-ppe-engine/
├── app/
│   ├── main.py                         # FastAPI setup and REST/WebSocket routes
│   ├── engine/
│   │   ├── ppe_engine.py               # Detection, tracking, verification, overlays, and stats
│   │   └── fire_smoke_engine.py        # Fire/smoke detector + confirmation worker
│   ├── integrations/
│   │   └── backend_client.py           # Sends alerts / heartbeat to the PetroVision API
│   └── models/
│       └── weights/
│           └── best.pt                 # Required PPE weights; not included in Git
├── assets/
│   ├── ppe-live-preview.jpg            # README demo and detection preview
│   └── victoris-demo.mp4               # Victoris demo video
├── tests/                              # Unit tests (no weights needed)
├── export_onnx.py                      # Export PPE weights to ONNX
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## ✅ Requirements and Model Weights

- Python **3.10**, as used by the `Dockerfile`.
- Ultralytics RT-DETR-compatible PPE weights at `app/models/weights/best.pt`.
- The PPE model must include the class names `helmet` and `hi_vis`, as expected by the engine.
- If it is not already available locally, Ultralytics downloads the `yolov8n.pt` person-detection weights on first run. Place the weights in the project working directory to avoid downloading them.
- The `openai/clip-vit-base-patch32` model and processor are downloaded on first run. Internet access is required unless they are already available in a cache used by the libraries.
- The engine selects CPU automatically and uses CUDA when detected. **CUDA availability alone does not guarantee real-time performance**; performance depends on hardware, input resolution, and frame rate.

Model weights are not included in the repository because model files (`*.pt` and `*.onnx`) are ignored by Git. Obtain them from a trusted source and comply with their licenses. The application cannot start without `best.pt`.

---

## 🚀 Local Setup

Run the following commands from the `petrovision-ppe-engine` directory.

### Windows — PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Place the PPE weights at `app\models\weights\best.pt`, then start the server:

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Linux / macOS

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Place the weights at `app/models/weights/best.pt`, then start the server:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

When the server starts, open:

- Swagger UI: [`http://localhost:8000/docs`](http://localhost:8000/docs)
- ReDoc: [`http://localhost:8000/redoc`](http://localhost:8000/redoc)

Models load during application startup. The first startup may take longer, especially if CLIP or the person-detection weights need to be downloaded.

### Docker

Make sure `app/models/weights/best.pt` exists locally **before** building the image. The weights are excluded from Git, but the Dockerfile copies them if they are present in the build context.

```bash
docker build -t petrovision-ppe .
docker run --rm -p 8000:8000 petrovision-ppe
```

This runs the container with its default configuration. GPU acceleration inside Docker requires compatible CUDA and PyTorch setup on the host; it is not enabled simply by building the image.

---

## 🌐 API Reference

### 1. Analyze a Video — `POST /api/v1/analyze/video`

Upload an `MP4` or `AVI` video as a multipart form field named `file`. The endpoint returns a URL for the annotated video and final tracking statistics.

```bash
curl -X POST "http://localhost:8000/api/v1/analyze/video" \
  -F "file=@./sample.mp4"
```

Example response shape (values are illustrative):

```json
{
  "status": "success",
  "message": "Video processed successfully.",
  "download_url": "/temp_videos/processed_sample.mp4",
  "statistics": {
    "total_workers": 3,
    "pass_count": 2,
    "violation_count": 1,
    "pass_ids": [286, 287],
    "violations_details": [
      {
        "id": 285,
        "missing": ["Vest"]
      }
    ]
  }
}
```

`download_url` is a path relative to the server. Prefix it with the host address, for example `http://localhost:8000`, to access the output. The uploaded input file is deleted after processing; generated videos are served from `temp_videos/` through FastAPI StaticFiles.

### 2. Live Stream — `WS /ws/analyze/live`

Connect to `ws://localhost:8000/ws/analyze/live`, then send a text message containing a Base64-encoded JPEG for each frame. The server accepts raw Base64 or a Data URL such as `data:image/jpeg;base64,...`.

**Client message:**

```text
data:image/jpeg;base64,<JPEG_BASE64>
```

**Server response:**

```json
{
  "image": "data:image/jpeg;base64,<PROCESSED_JPEG_BASE64>",
  "stats": {
    "total_workers_in_frame": 2,
    "pass_count": 1,
    "violation_count": 1,
    "pass_ids": ["286"],
    "violation_details": ["ID:285 (No Vest)"]
  }
}
```

`image` contains the annotated frame. `stats` may be `{}` when no worker is present or when the PASS / VIOLATION state has not changed since the last report. Do not assume that every frame includes a non-empty statistics object.

Minimal browser client example:

```javascript
const socket = new WebSocket("ws://localhost:8000/ws/analyze/live");

socket.addEventListener("open", () => {
  // Send a JPEG frame as Base64, with or without the data:image/jpeg;base64, prefix.
  socket.send(jpegDataUrl);
});

socket.addEventListener("message", (event) => {
  const result = JSON.parse(event.data);
  processedImage.src = result.image;
  if (Object.keys(result.stats).length > 0) {
    console.log("Safety status update:", result.stats);
  }
});
```

**Integration note:** Frames are sent as Base64 text, not as binary WebSocket messages. The client must convert camera frames to JPEG/Base64 and use a send rate appropriate for the available hardware.

### 3. Live-Stream Schema Documentation — `GET /api/v1/stream/docs`

This helper endpoint exposes the `LiveStatsResponse` schema in Swagger. The actual live stream is available at the `/ws/analyze/live` WebSocket endpoint, not through this route.

---

## 📊 Reading the Results

| Status | Meaning |
|---|---|
| 🟩 `PASS` | The engine detected both a helmet and a vest for the worker according to the current detection and smoothing rules. |
| 🟥 `VIOLATION (No Helmet)` | Helmet detection did not pass the current decision rules. |
| 🟥 `VIOLATION (No Vest)` | Vest detection and verification did not pass the current decision rules. |
| 🟥 `VIOLATION (No Helmet & Vest)` | Neither required PPE item passed the current decision rules. |

Tracking `ID`s associate a worker across frames within the same processing run. Recorded-video results aggregate observations per ID; live-stream results describe workers in the current frame after smoothing.

---

## 🧪 Optional ONNX Export

The engine checks for an `.engine` or `.onnx` file beside `best.pt` and uses it instead of the original weights if one is present. To export ONNX from `best.pt`:

```bash
python export_onnx.py
```

The script uses Ultralytics export with `dynamic=True`. Verify that the resulting file is compatible with your runtime and inference provider before deployment; exporting to ONNX does not guarantee acceleration on every device.

---

## 🔗 PetroVision Backend Integration

The engine watches **every camera added in the PetroVision dashboard**. Set two variables in `.env` (see `.env.example`):

| Variable | Value |
|---|---|
| `BACKEND_URL` | API address, e.g. `http://localhost:5187` |
| `BACKEND_API_KEY` | the API's `Detection:ApiKey` |

Nothing is set per camera. Every `BACKEND_CAMERAS_SEC` (15 s) the engine reads `GET /api/Detections/cameras` and
follows it (`app/integrations/fleet.py`):

| In the dashboard | In the engine |
|---|---|
| A camera is added | A pipeline starts for it: stream reader, its own person tracker and fire/smoke history, heartbeat |
| Its stream URL changes | Only that camera's pipeline restarts on the new address |
| Models or thresholds change | Applied to the running pipeline (PPE off = no PPE inference for that camera) |
| It is removed | Its pipeline stops |
| The API cannot be reached | Nothing stops; cameras keep being watched and detections are queued and retried |

The heavy models (RT-DETR, CLIP, YOLO fire/smoke) are loaded once and shared by all cameras. How many cameras
one engine keeps up with depends on the machine; `MAX_CAMERAS` (0 = no limit) caps it, and the cameras left out
are listed in `GET /api/v1/health`.

| Engine event | Backend call | Result in the dashboard |
|---|---|---|
| A worker's PPE violation is **confirmed** (3 s rule) | `POST /api/Detections` (multipart) — `type=PPE`, confidence, `reason` ("Missing helmet & vest"), `trackId`, annotated snapshot | Alert with evidence image, pushed live over SignalR |
| Fire confirmed (2 s) | `POST /api/Detections` — `type=Fire` + snapshot | **Incident** (Owner notified too) |
| Smoke confirmed (5 s) | `POST /api/Detections` — `type=Smoke` + snapshot | **High** alert (early warning) |
| Every 10 s, per camera | `POST /api/Detections/heartbeat` — online + fps | Camera Online/Offline + FPS |

Sending is done by a background queue per camera (`app/integrations/backend_client.py`): it never blocks the video
loop, retries network/5xx errors and logs 4xx (wrong key, unknown camera).

| Engine endpoint | |
|---|---|
| `GET /api/v1/cameras` | Every camera watched: connected, fps, models, backend status |
| `GET /api/v1/cameras/{id}/stream?fps=12` | That camera's annotated video (MJPEG); `fps` caps the frames sent (1–30) |
| `GET /api/v1/cameras/{id}/snapshot` | Its latest annotated frame (JPEG, already encoded); 404 while it is not streaming |
| `GET /api/v1/health` | Cameras watched / connected / left out, last camera-list refresh |
| `/api/v1/live/stats`, `/api/v1/stream/video`, `/ws/*`, `/live` | Take `?camera_id=` (default: the first camera) |

**Live view in the dashboard:** nothing to set. The API (`AiEngine:Url`) relays every camera's stream at 12 fps
(`GET /api/Cameras/{id}/live`) and its snapshots, kept one second and shared by all viewers
(`GET /api/Cameras/{id}/snapshot`), to signed-in users of the camera's department, so this service can stay on
the internal network.

**Without the API** (`BACKEND_URL` empty) the engine watches the single camera in `RTSP_CAMERA_URL` and reports nowhere.

### 📷 Camera sources

Cameras added in the dashboard use their stream URL (rtsp, rtsps, rtmp, http, https). A **USB webcam** cannot
be added there; set `CAMERA_ID` (the dashboard camera it stands for) and `RTSP_CAMERA_URL` to the device, and that
camera reads from it instead.

`RTSP_CAMERA_URL` accepts an IP camera (`rtsp://...`), an HTTP stream such as the *IP Webcam* phone app (`http://PHONE_IP:8080/video`), a video file, or a **USB webcam**: `0` on Windows, `/dev/video0` on Linux. USB webcams are opened in MJPG mode at `CAMERA_WIDTH`×`CAMERA_HEIGHT` (default 1280×720) so they deliver their full frame rate. In Docker on Linux, pass the device into the container (`devices: ["/dev/video0:/dev/video0"]`); Docker Desktop on Windows/macOS cannot pass USB cameras, so use an IP/phone camera there.

### 🔥 Fire & smoke

The YOLO26s model from `../petrovision-fire-smoke-detection` (classes `fire`, `smoke`) runs in its own thread about twice per second and draws its boxes on the same live stream. A box counts only at or above the camera's **Alert from** confidence in the dashboard (the threshold the API applies, so every confirmed event is accepted); `FIRE_SMOKE_CONF` (0.35) is the floor. The model is most accurate at about 0.46 (F1 0.94 on its validation set), so 45 % is a good setting; at 70 % many real flames are missed. When the API ignores a detection (threshold, duplicate, model off), the log says why. Point `FIRE_SMOKE_WEIGHTS` at its `best.pt`; without it the feature is simply off. Requires `ultralytics>=8.4`.

### 🧪 Tests

```bash
python -m unittest discover -s tests -v
```

The tests use fakes only (no weights, camera or GPU): backend client (camera list, multipart + snapshot, retries,
heartbeat, config), following the dashboard's cameras (fleet + the whole app with fake models), the fire/smoke
confirmation rules and camera source parsing. `tests/test_main_fleet.py` needs `httpx` (`pip install httpx`).

---

## 🔐 Deployment and Security Notes

- The current routes do not require authentication. Do not expose them directly to the public internet without adding appropriate authentication and authorization.
- The application currently allows all CORS origins (`allow_origins=["*"]`). Restrict this to trusted frontend origins before deployment.
- Add video-size and request-rate limits, validate uploaded files, and monitor memory and disk usage. Processed videos are stored in `temp_videos/`.
- Do not commit model weights or secrets. Model weights are excluded from the repository by default.
- Follow applicable privacy and camera-footage retention requirements, and provide human review for important alerts.

---

## ⚠️ Known Limitations

- Detection quality depends on the `best.pt` training data, camera angle, lighting, resolution, occlusion, and the colors and design of the PPE.
- CLIP checks the visual appearance of a vest crop using two text descriptions. It is not a certified test of material reflectivity or compliance with a safety standard.
- The service cannot start without `best.pt`. First-time YOLO and CLIP downloads require access to their model sources unless the weights are already available locally.
- PPE model weights and accuracy reports are not included in the repository; no Precision/Recall figures or latency guarantees are provided here.
- Confidence thresholds, CLIP check intervals, and smoothing rules are currently hard-coded in the engine. Changing them requires code changes and validation on representative site data.
- Videos with unsupported codecs or very large files may require conversion or environment tuning. Codec support depends on the OpenCV build and system libraries.

---

## 🗺️ Key Paths

| Path | Description |
|---|---|
| `app/main.py` | Application setup, HTTP and WebSocket routes, and processed-video hosting. |
| `app/engine/ppe_engine.py` | Detection, tracking, PPE association, voting, overlays, and statistics. |
| `app/models/weights/best.pt` | Required local PPE weights; not stored in Git. |
| `requirements.txt` | Required Python packages. |
| `Dockerfile` | Python 3.10 container image running Uvicorn on port 8000. |
| `export_onnx.py` | Export RT-DETR PPE weights to ONNX. |

---

<div align="center">

### PetroVision 360 — A clearer view of workplace safety

**Detect · Track · Verify · Protect**

</div>
