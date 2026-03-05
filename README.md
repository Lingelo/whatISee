# WhatISee

Real-time visual detection app — objects, emotions, and hand gestures.

## Features

### Object Detection
- **YOLOv8** models (Nano, Small, Medium) for 80-class COCO detection
- **YOLOv8-OBB** models for oriented bounding boxes on aerial/DOTA imagery
- Upload an image or use your webcam for live detection

### Emotion Detection
- **DeepFace** with FER2013 — 7 emotions (happy, sad, angry, surprise, fear, disgust, neutral)
- Face bounding boxes color-coded by dominant emotion
- Per-face emotion breakdown with confidence scores

### Hand Detection
- **MediaPipe GestureRecognizer** — 21-point hand skeleton with connections
- Gesture classification with emoji display:
  - Thumbs Up/Down, Peace, Rock On, I Love You, OK, Pinch, Call Me, Vulcan, Pointing, Gun, Fist, Open Palm, Middle Finger, and more
- Up to 4 hands simultaneously

### General
- Upload or webcam mode for all detection types
- Confidence slider (0.05 - 0.95)
- Model selector per detection mode
- Models management page with download status

## Architecture

```
whatisee/
  backend/          Python / FastAPI
    app/
      routers/      API endpoints (detect, stream)
      services/     YOLO, DeepFace, MediaPipe
      models/       Pydantic schemas
    models/         ML model files (.pt, .task)
  frontend/         React / TypeScript / Vite / Tailwind
    src/
      pages/        DetectPage, ModelsPage
      components/   Navbar, DetectionCanvas
      lib/          API client
```

## Setup

### Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -e .
uvicorn app.main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

The frontend proxies `/api` to the backend on port 8000 (configured in `vite.config.ts`).

## Tech Stack

| Layer | Tech |
|-------|------|
| Backend | Python 3.12+, FastAPI, Uvicorn |
| Object Detection | Ultralytics YOLOv8 |
| Emotion Detection | DeepFace (FER2013) |
| Hand Detection | MediaPipe GestureRecognizer |
| Frontend | React 19, TypeScript, Vite 7, Tailwind CSS 4 |
| Webcam | Canvas + requestAnimationFrame loop |
