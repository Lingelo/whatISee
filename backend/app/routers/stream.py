import asyncio
import io
import json

import cv2
import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.services.yolo import yolo_service
from PIL import Image

router = APIRouter(tags=["stream"])


@router.websocket("/ws/detect")
async def websocket_detect(websocket: WebSocket):
    """WebSocket endpoint for real-time detection.

    Protocol:
    - Client sends binary frames (JPEG images)
    - Server responds with JSON detection results
    """
    await websocket.accept()

    try:
        while True:
            data = await websocket.receive_bytes()
            image = Image.open(io.BytesIO(data)).convert("RGB")
            result = yolo_service.detect(image)

            await websocket.send_text(result.model_dump_json())
    except WebSocketDisconnect:
        pass


@router.websocket("/ws/rtsp")
async def websocket_rtsp(websocket: WebSocket):
    """WebSocket endpoint that reads from an RTSP stream and sends detections.

    Client sends a JSON message with {"url": "rtsp://..."} to start.
    Server streams back detection results.
    """
    await websocket.accept()

    try:
        init = await websocket.receive_text()
        config = json.loads(init)
        rtsp_url = config.get("url", "")

        if not rtsp_url:
            await websocket.send_text(json.dumps({"error": "No RTSP URL provided"}))
            return

        cap = cv2.VideoCapture(rtsp_url)
        if not cap.isOpened():
            await websocket.send_text(
                json.dumps({"error": f"Cannot open stream: {rtsp_url}"})
            )
            return

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    await asyncio.sleep(0.1)
                    continue

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(frame_rgb)
                result = yolo_service.detect(image)

                # Encode frame as JPEG for client display
                _, jpeg = cv2.imencode(".jpg", frame)
                frame_b64 = __import__("base64").b64encode(jpeg.tobytes()).decode()

                payload = result.model_dump()
                payload["frame"] = frame_b64

                await websocket.send_text(json.dumps(payload))
                await asyncio.sleep(0.033)  # ~30fps cap
        finally:
            cap.release()

    except WebSocketDisconnect:
        pass
