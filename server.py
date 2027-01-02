"""
Deployable FastAPI Web Server for Blind Vision Assistant
------------------------------------------------------
Exposes the real-time YOLO object detector, spatial action guidance,
ActiveSceneTracker, and Gemini scene analysis over HTTP and WebSockets
so any browser (desktop or mobile) can run the assistant without local
Windows-only audio/camera dependencies.
"""

import asyncio
import io
import json
import os
import threading
import time

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from action_detector import (
    detect_human_actions_and_guidance,
    generate_current_view_narration,
)
from active_tracker import ActiveSceneTracker
import detector
import scene_analyzer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

app = FastAPI(
    title="Blind Vision Assistant API",
    description="Real-time AI vision guidance and navigation server",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Serialize GPU/CPU YOLO calls cleanly across concurrent WebSocket frames
inference_lock = threading.Lock()


def _decode_image_bytes(raw_bytes: bytes):
    """Decodes JPEG/PNG bytes into a BGR OpenCV image array."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    if arr.size == 0:
        return None
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _run_detection(frame):
    with inference_lock:
        return detector.detect_objects(frame)


@app.get("/")
async def index():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return JSONResponse({"message": "Blind Vision Assistant API is running."})


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "device": detector.device,
        "model": detector.model_path,
        "gemini_configured": scene_analyzer.model is not None,
    }


@app.post("/api/analyze")
async def analyze_image(file: UploadFile = File(...)):
    """Stateless single-frame detection and spatial guidance endpoint."""
    raw = await file.read()
    frame = _decode_image_bytes(raw)
    if frame is None:
        return JSONResponse({"error": "Invalid image file."}, status_code=400)

    t0 = time.perf_counter()
    objects = await asyncio.to_thread(_run_detection, frame)
    inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    h, w, _ = frame.shape
    _, emergency_warnings, safe_path = detect_human_actions_and_guidance(objects, w)
    full_view = generate_current_view_narration(objects, w)

    return {
        "width": w,
        "height": h,
        "inference_ms": inference_ms,
        "objects": objects,
        "emergency_warnings": emergency_warnings,
        "safe_path": safe_path,
        "full_view": full_view,
    }


@app.post("/api/describe-scene")
async def describe_scene_endpoint(file: UploadFile = File(...)):
    """Runs Gemini Vision scene analysis on an uploaded frame."""
    raw = await file.read()
    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return JSONResponse({"error": "Invalid image upload."}, status_code=400)

    description = await asyncio.to_thread(scene_analyzer.describe_pil_image, image)
    return {"description": description}


@app.websocket("/ws/vision")
async def vision_websocket(websocket: WebSocket):
    """
    Real-time bidirectional vision channel.
    - Client sends binary JPEG frames -> server returns bounding boxes & tracked guidance.
    - Client sends JSON text commands ('current_view', 'safe_path', 'reset_tracker') -> server responds immediately.
    """
    await websocket.accept()
    tracker = ActiveSceneTracker()
    last_objects = []
    last_width = 640

    try:
        while True:
            message = await websocket.receive()

            if message.get("type") == "websocket.disconnect":
                break

            if "bytes" in message and message["bytes"] is not None:
                frame = _decode_image_bytes(message["bytes"])
                if frame is None:
                    continue

                t0 = time.perf_counter()
                objects = await asyncio.to_thread(_run_detection, frame)
                inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                h, w, _ = frame.shape
                last_objects = objects
                last_width = w

                speech_text, is_priority = tracker.process_frame(objects, w)
                _, _, safe_path = detect_human_actions_and_guidance(objects, w)

                await websocket.send_json(
                    {
                        "type": "frame_result",
                        "width": w,
                        "height": h,
                        "inference_ms": inference_ms,
                        "objects": objects,
                        "speech_text": speech_text,
                        "is_priority": is_priority,
                        "safe_path": safe_path,
                    }
                )

            elif "text" in message and message["text"] is not None:
                try:
                    payload = json.loads(message["text"])
                except Exception:
                    continue

                action = payload.get("action")

                if action == "current_view":
                    narration = generate_current_view_narration(last_objects, last_width)
                    await websocket.send_json(
                        {
                            "type": "command_result",
                            "action": "current_view",
                            "speech_text": narration,
                            "is_priority": True,
                        }
                    )
                elif action == "safe_path":
                    _, _, safe_path = detect_human_actions_and_guidance(last_objects, last_width)
                    await websocket.send_json(
                        {
                            "type": "command_result",
                            "action": "safe_path",
                            "speech_text": safe_path,
                            "is_priority": True,
                        }
                    )
                elif action == "reset_tracker":
                    tracker = ActiveSceneTracker()
                    await websocket.send_json(
                        {
                            "type": "status",
                            "message": "Tracker reset.",
                        }
                    )

    except WebSocketDisconnect:
        pass
    except Exception:
        try:
            await websocket.close()
        except Exception:
            pass


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
