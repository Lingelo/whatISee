import io

from fastapi import APIRouter, File, Query, UploadFile
from PIL import Image

from app.models.schemas import ChangeDetectionResult
from app.services.change_detector import change_detector_service

router = APIRouter(prefix="/changes", tags=["change-detection"])


@router.post("/compare", response_model=ChangeDetectionResult)
async def compare_images(
    before: UploadFile = File(..., description="Image before"),
    after: UploadFile = File(..., description="Image after"),
    threshold: int = Query(30, ge=1, le=255, description="Change sensitivity"),
    model: str | None = Query(None, description="Detection model to use"),
):
    img_before = Image.open(io.BytesIO(await before.read())).convert("RGB")
    img_after = Image.open(io.BytesIO(await after.read())).convert("RGB")

    return change_detector_service.detect_changes(
        img_before, img_after, threshold, model
    )
