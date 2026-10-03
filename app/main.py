import os
import shutil
from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import tempfile
from fastapi.middleware.cors import CORSMiddleware
import base64
import cv2
import numpy as np
from pathlib import Path
from pathlib import Path
from app.engine.ppe_engine import PetroVisionUltimateEngine

# 1. Initialize the PetroVision Engine using a safe relative path
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "weights" / "best.pt"

engine = PetroVisionUltimateEngine(str(MODEL_PATH))

# 2. API Metadata & Setup (Pure English)
app = FastAPI(
    title="PetroVision 360 AI Engine API",
    description="""
    **Enterprise AI API for Industrial Safety & Predictive Maintenance.**
    
    Provides real-time Personal Protective Equipment (PPE) detection and tracking.
    
    ### Core Features:
    * **Live Stream (WebSocket):** Real-time video processing with zero-trust validation and state-smoothing (Anti-Flickering).
    * **Video Processing (REST):** Upload recorded videos, process them, and return JSON statistics along with the processed video URL.
    """,
    version="1.1.0",
    contact={
        "name": "Mohamed Ahmed Salama",
        "url": "https://github.com/m7hamedsalama",
    },
    docs_url="/docs",
    redoc_url="/redoc"
)

# Ensure temp directory exists and mount it as static files for URL access
os.makedirs("temp_videos", exist_ok=True)
app.mount("/temp_videos", StaticFiles(directory="temp_videos"), name="temp_videos")

# Enable CORS for frontend and backend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins to communicate with the API
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. Schemas for Documentation (Used by Backend Team to understand the JSON structure)
class LiveStatsResponse(BaseModel):
    total_workers_in_frame: int = Field(..., description="Total number of workers currently detected")
    pass_count: int = Field(..., description="Number of fully compliant workers")
    violation_count: int = Field(..., description="Number of workers with violations")
    pass_ids: list[str] = Field(..., description="Tracking IDs of compliant workers")
    violation_details: list[str] = Field(..., description="List of strings detailing violations", example=["ID:56 (No Helmet & Vest)"])

# 4. REST Endpoint: Video Upload, Processing, and JSON Statistics Response
@app.post(
    "/api/v1/analyze/video", 
    tags=["Video Processing Analytics"],
    summary="Upload and Analyze Video File",
    description="Upload an MP4 or AVI video file. The PetroVision 360 Engine will process it and return a JSON response containing the download URL and full safety statistics."
)
async def analyze_video_upload(file: UploadFile = File(...)):
    safe_filename = file.filename.replace(" ", "_")
    input_path = os.path.abspath(f"temp_videos/input_{safe_filename}").replace("\\", "/")
    output_path = os.path.abspath(f"temp_videos/processed_{safe_filename}").replace("\\", "/")
    
    # Save uploaded file securely
    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    try:
        # Process the video using the AI Engine and capture statistics dictionary
        stats = engine.process_video(input_path, output_path) 
        
        # Safety check: Ensure OpenCV generated the output file successfully
        if not os.path.exists(output_path):
            raise RuntimeError("AI Engine failed to generate the processed video. Please check the uploaded file format.")
        
        # Return structured JSON response with download URL and full statistics for the Backend
        return {
            "status": "success",
            "message": "Video processed successfully.",
            "download_url": f"/temp_videos/processed_{safe_filename}",
            "statistics": stats
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Clean up the raw uploaded input file
        if os.path.exists(input_path):
            os.remove(input_path)

# 5. WebSocket Endpoint: Live Camera Streaming & Data
@app.websocket("/ws/analyze/live")
async def live_stream_endpoint(websocket: WebSocket):
    """
    **WebSocket Live Stream Endpoint**
    
    Connect to this endpoint via `ws://<host>:<port>/ws/analyze/live`.
    * **Receive:** Send Base64 encoded JPEG frames.
    * **Send:** Returns a JSON object containing `image` (Base64 rendered frame) and `stats` (LiveStatsResponse structure).
    """
    await websocket.accept()
    try:
        while True:
            # Receive frame from client
            data = await websocket.receive_text()
            
            # Decode frame from Base64
            encoded_data = data.split(',')[1] if ',' in data else data
            nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            # Pass frame to the AI Engine
            processed_frame, stats = engine.process_frame(frame)
            
            # Re-encode the processed frame to send back over WebSocket
            _, buffer = cv2.imencode('.jpg', processed_frame)
            encoded_processed_frame = base64.b64encode(buffer).decode('utf-8')
            response_image = f"data:image/jpeg;base64,{encoded_processed_frame}"
            
            # Send the real-time results back
            await websocket.send_json({"image": response_image, "stats": stats})
            
    except WebSocketDisconnect:
        print("Client disconnected from Live Stream.")
    except Exception as e:
        print(f"WebSocket Error: {e}")

# 6. Dummy Endpoint for Swagger UI WebSocket Documentation
@app.get(
    "/api/v1/stream/docs", 
    tags=["Live Camera Streaming"],
    summary="WebSocket Data Structure Documentation (Read-Only)",
    description="""
    **Notice for Backend Team:** 
    This is a dummy endpoint designed strictly for documenting the data structure. 
    
    To connect to the live stream, please use the WebSocket URL:
    `ws://<host>:<port>/ws/analyze/live`
    
    The structure shown below (LiveStatsResponse) represents the exact JSON payload that will be sent in real-time with each processed frame.
    """,
    response_model=LiveStatsResponse
)
async def websocket_documentation_dummy():
    """Dummy endpoint to force Swagger UI to display WebSocket data schemas."""
    pass