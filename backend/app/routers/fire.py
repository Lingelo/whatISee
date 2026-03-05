from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from app.models.schemas import DetectionResult, FireWatchResult
from app.services.firms import firms_service
from app.services.yolo import yolo_service

router = APIRouter(prefix="/fire", tags=["fire"])


@router.get("/hotspots", response_model=FireWatchResult)
async def get_fire_hotspots(
    lat: float = Query(..., description="Center latitude"),
    lon: float = Query(..., description="Center longitude"),
    radius_km: float = Query(100, description="Search radius in km"),
    days: int = Query(1, ge=1, le=10, description="Number of days to look back"),
):
    try:
        return await firms_service.get_hotspots(lat, lon, radius_km, days)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/detect", response_model=DetectionResult)
async def detect_fire_in_image(
    file: UploadFile = File(...),
    confidence: float | None = Query(None, ge=0.0, le=1.0),
):
    """Detect fire/smoke in an uploaded image using the fire-specific model."""
    image_bytes = await file.read()
    # Use fire-specific model if available, fallback to default
    model_name = "fire_best.pt"
    try:
        return yolo_service.detect_from_bytes(image_bytes, model_name, confidence)
    except Exception:
        return yolo_service.detect_from_bytes(image_bytes, None, confidence)
