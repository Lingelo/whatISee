# CLAUDE.md — WhatISee

## Project Overview

WhatISee is a real-time visual detection web app with 3 detection modes: objects (YOLO), emotions (DeepFace), and hands (MediaPipe). Monorepo with a Python/FastAPI backend and React/TypeScript frontend.

## Repository Structure

```
backend/
  app/
    main.py              FastAPI app, CORS, router registration
    config.py            Settings (models_dir, datasets_dir, uploads_dir)
    routers/
      detect.py          POST /detect/image, /detect/emotions, /detect/hands, GET /detect/models
      stream.py          WebSocket streaming (legacy, may be unused)
      train.py           Training router (legacy, may be unused)
      changes.py         Change detection (legacy, may be unused)
    services/
      yolo.py            YOLOv8 service — singleton, model cache, OBB support
      emotion.py         DeepFace emotion analysis — numpy type conversion for JSON
      hands.py           MediaPipe GestureRecognizer — singleton cache, custom gesture classifier
    models/
      schemas.py         Pydantic models (DetectionResult, BoundingBox, OBB variants)
  models/                ML model files (.pt, .task) — not in git

frontend/
  src/
    App.tsx              Root — 2 tabs: detect, models
    pages/
      DetectPage.tsx     Main page — Objects/Emotions/Hands modes, Upload/Webcam
      ModelsPage.tsx     Model management — download, status, descriptions
    components/
      Navbar.tsx         Top nav with tab switching
      DetectionCanvas.tsx Canvas overlay for YOLO bounding boxes
    lib/
      api.ts             API client — all fetch calls, TypeScript interfaces
```

## Key Technical Decisions

- **MediaPipe new Tasks API** (v0.10+): `mp.solutions.hands` no longer exists. Uses `mediapipe.tasks.python.vision.GestureRecognizer` with a downloaded `.task` model file at `backend/models/gesture_recognizer.task`.
- **Gesture classification**: 2-phase approach — trust MediaPipe's ML gesture first, fall back to landmark-based heuristics only when MediaPipe returns "None".
- **Recognizer caching**: `_recognizer_cache` dict keyed by confidence float. One instance per distinct confidence value, reused across requests.
- **DeepFace numpy serialization**: DeepFace returns numpy types that FastAPI can't JSON-serialize. All values are explicitly cast to native Python types (`float()`, `int()`, `round()`).
- **Webcam frame loop**: `requestAnimationFrame` + `toBlob` + fetch. A `busyRef` flag prevents request pile-up when the backend is slow.
- **URL.createObjectURL cleanup**: `revokeObjectURL` is called on the previous blob before creating a new one to prevent memory leaks.

## Running

```bash
# Backend
cd backend && source .venv/bin/activate
uvicorn app.main:app --reload --port 8000

# Frontend
cd frontend && npm run dev
```

Frontend proxies `/api` to `localhost:8000` via Vite config.

## Commands

- `cd frontend && npx --package typescript tsc --noEmit` — TypeScript type check
- `cd frontend && npm run build` — Production build
- `cd backend && .venv/bin/python -c "from app.services.hands import analyze_hands; print('OK')"` — Verify backend imports

## Patterns & Conventions

- Backend endpoints return plain dicts, not Pydantic models (except `/detect/image`)
- Frontend uses canvas-based rendering for static images, SVG overlays for webcam
- All detection results include bounding boxes with `x1, y1, x2, y2` pixel coordinates
- Confidence slider range: 0.05-0.95 with 0.05 step
- Mode switching resets `selectedModel` to "" and clears all detection results

## Known Legacy Code

`main.py` still imports and registers `train`, `changes`, and `stream` routers. The corresponding frontend pages were deleted. These routers could be cleaned up.
