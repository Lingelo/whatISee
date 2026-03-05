import io

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from PIL import Image

from app.models.schemas import DetectionResult
from app.services.emotion import analyze_emotions
from app.services.hands import analyze_hands
from app.services.yolo import yolo_service

router = APIRouter(prefix="/detect", tags=["detection"])


@router.post("/image", response_model=DetectionResult)
async def detect_image(
    file: UploadFile = File(...),
    model: str | None = Query(None, description="Model name (e.g. yolov8n.pt)"),
    confidence: float | None = Query(None, ge=0.0, le=1.0),
):
    image_bytes = await file.read()
    return yolo_service.detect_from_bytes(image_bytes, model, confidence)


@router.post("/emotions")
async def detect_emotions(
    file: UploadFile = File(...),
    confidence: float = Query(0.5, ge=0.0, le=1.0, description="Min face confidence"),
):
    """Detect faces and analyze emotions."""
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    faces = analyze_emotions(image)
    filtered = [f for f in faces if f["confidence"] >= confidence]
    return {"faces": filtered}


@router.post("/hands")
async def detect_hands(
    file: UploadFile = File(...),
    confidence: float = Query(0.5, ge=0.0, le=1.0, description="Min detection confidence"),
):
    """Detect hands, landmarks, and gestures."""
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    hands = analyze_hands(image, confidence)
    return {"hands": hands}


@router.get("/models")
async def list_models() -> list[dict]:
    return yolo_service.list_models()


@router.post("/models/{model_name}/download")
async def download_model(model_name: str):
    """Trigger download of a model (blocking)."""
    try:
        yolo_service.download_model(model_name)
        return {"status": "ok", "model": model_name}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
