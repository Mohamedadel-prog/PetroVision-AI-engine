import os
import cv2
import time
import base64
import multiprocessing as mp
from fastapi import FastAPI, Query, HTTPException
from fastapi import File, UploadFile
import shutil
import uuid
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from app.engine.core_engine import PetroVisionUltimateEngine

app = FastAPI(title="PetroVision 360 API - Enterprise Edition", version="1.0")

os.makedirs("outputs", exist_ok=True)
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

# 1. Set up the Multiprocessing Manager for data exchange between processes
manager = mp.Manager()
shared_data = manager.dict({
    'raw_frame': None,           
    'latest_annotated': None,    
    'is_running': True         
})

def ai_worker_process(shared_dict, weights_path):
    """
    This worker runs in an isolated process (occupying a separate CPU core).
    It analyzes frames with maximum accuracy and updates the results without blocking the live stream.
    """
    print("[AI Core] Booting Ultimate Engine in isolated process...")
    # The model is loaded here inside its dedicated process to avoid GIL bottlenecks
    engine = PetroVisionUltimateEngine(ppe_weights=weights_path)
    print("[AI Core] Engine Loaded and Ready!")
    
    while shared_dict['is_running']:
        current_frame = shared_dict['raw_frame']
        
        if current_frame is not None:
            # Process the frame with maximum accuracy
            # The model takes its full required time here without freezing the video stream
            processed, _ = engine.process_frame(current_frame.copy())
            
            # Update the shared dictionary with the latest annotated frame ready for display
            shared_dict['latest_annotated'] = processed
        else:
            # Short sleep to release the CPU if no frame is available yet
            time.sleep(0.01)

# 2. Start the AI worker process in the background on application startup
@app.on_event("startup")
def startup_event():
    global ai_process
    weights_loc = "app/models/weights/best.pt"
    ai_process = mp.Process(target=ai_worker_process, args=(shared_data, weights_loc))
    ai_process.daemon = True
    ai_process.start()

@app.on_event("shutdown")
def shutdown_event():
    shared_data['is_running'] = False
    if ai_process.is_alive():
        ai_process.join(timeout=2)

def generate_live_stream(source):
    """
    High-speed camera stream: 
    Displays the video smoothly and overlays the latest available AI results asynchronously.
    """
    if isinstance(source, str) and source.isdigit():
        source = int(source)
        
    cap = cv2.VideoCapture(source)
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
            
        # 1. Send the raw frame immediately to the isolated AI engine
        shared_data['raw_frame'] = frame
        
        # 2. Display the latest annotated frame; if not available, show the raw frame
        annotated = shared_data.get('latest_annotated')
        display_frame = annotated if annotated is not None else frame
        
        # 3. Encode the image quickly and yield it to the HTTP stream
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


@app.post("/api/v1/analyze/video", tags=["Video Processing"])
async def analyze_video(file: UploadFile = File(...)):
 
    temp_input_path = f"temp_{file.filename}"
    with open(temp_input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
 
    unique_id = str(uuid.uuid4())[:8]
    output_filename = f"outputs/processed_{unique_id}_{file.filename}"

    try:
        print(f"[Offline Processing] User uploaded: {file.filename}")
        
    
        weights_loc = "app/models/weights/best.pt"
        offline_engine = PetroVisionUltimateEngine(ppe_weights=weights_loc)
        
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