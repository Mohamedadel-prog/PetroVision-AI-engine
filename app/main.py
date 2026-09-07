import os
import cv2
import numpy as np
import base64
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from app.engine.ppe_engine import PetroVisionUltimateEngine

app = FastAPI(title="PetroVision 360 API", version="1.0")

os.makedirs("outputs", exist_ok=True)
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

print("⏳ Initializing AI Engine in Memory...")
engine = PetroVisionUltimateEngine(ppe_weights="app/models/weights/best.pt")

class VideoRequest(BaseModel):
    input_path: str      
    output_filename: str 

@app.post("/api/v1/analyze/video")
async def analyze_video(request: VideoRequest):
    """(Endpoint 1) is designed for processing recorded videos."""
    if not os.path.exists(request.input_path):
        raise HTTPException(status_code=404, detail="Input video not found")
        
    output_path = f"outputs/{request.output_filename}"
    try:
        stats = engine.process_video(request.input_path, output_path)
        return {"status": "success", "stats": stats, "video_url": f"/outputs/{request.output_filename}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.websocket("/ws/analyze/live")
async def analyze_live(websocket: WebSocket):
    """(Endpoint 2) is designed for real-time processing of live webcam streams."""
    await websocket.accept()
    try:
        while True:
            # 1. Receiving the image from the webcam
            data = await websocket.receive_text()
            
            # 2. Decode the image so that OpenCV can understand it.
            encoded_data = data.split(',')[1] if ',' in data else data
            nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            # 3. Processing the instantaneous frame
            processed_frame, stats = engine.process_frame(frame)
            
            # 4. Re-encrypt the image to return it to the browser.
            _, buffer = cv2.imencode('.jpg', processed_frame)
            response_b64 = base64.b64encode(buffer).decode('utf-8')
            
            #5. Send the drawn image and statistics
            await websocket.send_json({
                "image": f"data:image/jpeg;base64,{response_b64}",
                "stats": stats
            })
    except WebSocketDisconnect:
        print("⚠️ Client disconnected from live stream.")