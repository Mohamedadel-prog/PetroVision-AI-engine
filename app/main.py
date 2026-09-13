import os
import cv2
import time
import shutil
import uuid
import numpy as np
import multiprocessing as mp
from multiprocessing import shared_memory
from fastapi import FastAPI, Query, HTTPException, File, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from app.engine.core_engine import PetroVisionUltimateEngine

app = FastAPI(title="PetroVision 360 API - Enterprise Edition", version="1.0")

os.makedirs("outputs", exist_ok=True)
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

WEIGHTS_PATH = "app/models/weights/best.pt"

# ---------------------------------------------------------------------------
 
 
# ---------------------------------------------------------------------------
MAX_H, MAX_W = 1080, 1920  # adjust to the largest resolution your cameras use
FRAME_BYTES = MAX_H * MAX_W * 3

def _get_or_create_shm(name, size):
    try:
        return shared_memory.SharedMemory(name=name, create=True, size=size)
    except FileExistsError:
        # Leftover from a previous run/crash - attach to it instead of failing.
        existing = shared_memory.SharedMemory(name=name, create=False, size=size)
        return existing

raw_shm = _get_or_create_shm("petrovision_raw", FRAME_BYTES)
annotated_shm = _get_or_create_shm("petrovision_annotated", FRAME_BYTES)

raw_ready = mp.Value('b', 0)        # 1 = a new raw frame is waiting for the AI worker
result_ready = mp.Value('b', 0)     # 1 = a new annotated frame is ready to display
frame_dims = mp.Array('i', [0, 0])  # current (height, width) written into the buffers
is_running = mp.Value('b', 1)


def ai_worker_process(weights_path):
    """
    Runs in an isolated process (separate CPU core / own CUDA context).
    Reads raw frames straight out of shared memory (no pickling), analyzes them
    with maximum accuracy, and writes the annotated result back to shared memory.
    """
    print("[AI Core] Booting Ultimate Engine in isolated process...")
    engine = PetroVisionUltimateEngine(ppe_weights=weights_path)
    print("[AI Core] Engine Loaded and Ready!")

    local_raw = shared_memory.SharedMemory(name="petrovision_raw")
    local_annotated = shared_memory.SharedMemory(name="petrovision_annotated")
    raw_view = np.ndarray((MAX_H, MAX_W, 3), dtype=np.uint8, buffer=local_raw.buf)
    ann_view = np.ndarray((MAX_H, MAX_W, 3), dtype=np.uint8, buffer=local_annotated.buf)

    try:
        while is_running.value:
            if raw_ready.value:
                h, w = frame_dims[0], frame_dims[1]
                if h == 0 or w == 0:
                    time.sleep(0.005)
                    continue

                # .copy() so the AI can take its time without the producer
                # overwriting the buffer underneath it mid-inference.
                frame = raw_view[:h, :w].copy()
                raw_ready.value = 0  # buffer consumed, producer may write again

                processed, _ = engine.process_frame(frame)

                ann_view[:h, :w] = processed
                result_ready.value = 1
            else:
                time.sleep(0.005)  # release the CPU while waiting for a frame
    finally:
        local_raw.close()
        local_annotated.close()


@app.on_event("startup")
def startup_event():
    global ai_process
    is_running.value = 1
    ai_process = mp.Process(target=ai_worker_process, args=(WEIGHTS_PATH,))
    ai_process.daemon = True
    ai_process.start()


@app.on_event("shutdown")
def shutdown_event():
    is_running.value = 0
    if ai_process.is_alive():
        ai_process.join(timeout=2)
    for shm in (raw_shm, annotated_shm):
        try:
            shm.close()
            shm.unlink()
        except FileNotFoundError:
            pass


def generate_live_stream(source):
    """
    High-speed camera stream: displays video smoothly and overlays the latest
    available AI results asynchronously via the shared-memory buffers above.
    """
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    cap = cv2.VideoCapture(source)
    raw_view = np.ndarray((MAX_H, MAX_W, 3), dtype=np.uint8, buffer=raw_shm.buf)
    ann_view = np.ndarray((MAX_H, MAX_W, 3), dtype=np.uint8, buffer=annotated_shm.buf)

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        h, w = frame.shape[:2]
        if h > MAX_H or w > MAX_W:
            # Downscale rather than overrun the shared buffer.
            scale = min(MAX_H / h, MAX_W / w)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
            h, w = frame.shape[:2]

        # 1. Publish the raw frame to the isolated AI engine, but only once it
        #    has finished consuming the previous one (drop frames instead of
        #    queuing -- for live video, the latest frame is what matters).
        if not raw_ready.value:
            frame_dims[0], frame_dims[1] = h, w
            raw_view[:h, :w] = frame
            raw_ready.value = 1

        # 2. Display the latest annotated frame if one is ready, else the raw frame.
        display_frame = ann_view[:h, :w].copy() if result_ready.value else frame

        # 3. Encode and yield to the HTTP stream.
        ret, buffer = cv2.imencode('.jpg', display_frame)
        if ret:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

    cap.release()


@app.get("/api/v1/stream", tags=["Live Streaming"])
async def stream_video(source: str = Query(..., description="Enter 0 or RTSP link")):
    return StreamingResponse(
        generate_live_stream(source),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


# ---------------------------------------------------------------------------
# Offline processing used to instantiate PetroVisionUltimateEngine() PER
# REQUEST, which reloads YOLO + RTDETR + CLIP from disk onto the GPU every
# single time (multi-second dead time per request, plus repeated VRAM churn).
# Load ONE engine at startup and reuse it for every /analyze/video call.
# ---------------------------------------------------------------------------
offline_engine: PetroVisionUltimateEngine | None = None

@app.on_event("startup")
def load_offline_engine():
    global offline_engine
    print("[Offline Engine] Loading once at startup for reuse across requests...")
    offline_engine = PetroVisionUltimateEngine(ppe_weights=WEIGHTS_PATH)
    print("[Offline Engine] Ready.")


@app.post("/api/v1/analyze/video", tags=["Video Processing"])
async def analyze_video(file: UploadFile = File(...)):

    temp_input_path = f"temp_{file.filename}"
    with open(temp_input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    unique_id = str(uuid.uuid4())[:8]
    output_filename = f"outputs/processed_{unique_id}_{file.filename}"

    try:
        print(f"[Offline Processing] User uploaded: {file.filename}")
 
        stats = offline_engine.process_video(temp_input_path, output_filename)

        return {
            "status": "success",
            "message": "Video processed successfully.",
            "download_url": f"/{output_filename}",
            "statistics": stats
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(temp_input_path):
            os.remove(temp_input_path)