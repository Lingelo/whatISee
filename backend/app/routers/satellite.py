import base64
import io

from fastapi import APIRouter, Query

from app.services.satellite import capture_satellite_area, get_capture_bounds
from app.services.yolo import yolo_service

router = APIRouter(prefix="/satellite", tags=["satellite"])


def pixel_to_geo(
    px: float,
    py: float,
    img_w: int,
    img_h: int,
    bounds: tuple[float, float, float, float],
) -> tuple[float, float]:
    """Convert pixel coords to lat/lon. bounds = (south, west, north, east)."""
    south, west, north, east = bounds
    lon = west + (px / img_w) * (east - west)
    lat = north - (py / img_h) * (north - south)
    return lat, lon


# Classes that indicate fire/smoke (COCO doesn't have them, but custom models might)
FIRE_CLASSES = {"fire", "smoke", "flame", "wildfire", "burning"}


@router.get("/capture")
async def capture_and_detect(
    lat: float = Query(..., description="Center latitude"),
    lon: float = Query(..., description="Center longitude"),
    zoom: int = Query(17, ge=3, le=19, description="Zoom level"),
    grid: int = Query(3, ge=1, le=5, description="Grid size (e.g. 3 = 3x3 tiles)"),
    model: str | None = Query(None, description="YOLO model to use"),
    confidence: float | None = Query(None, ge=0.0, le=1.0),
):
    """Capture satellite tiles from ESRI and run object detection."""
    image = await capture_satellite_area(lat, lon, zoom, grid)
    bounds = get_capture_bounds(lat, lon, zoom, grid)

    use_model = model or "yolov8n-obb.pt"
    is_obb = yolo_service.is_obb_model(use_model)

    geo_detections = []

    if is_obb:
        result = yolo_service.detect_obb(image, use_model, confidence)
        for det in result.detections:
            geo_points = [
                pixel_to_geo(px, py, image.width, image.height, bounds)
                for px, py in det.points
            ]
            # Compute axis-aligned bounding rect from polygon for compatibility
            lats = [p[0] for p in geo_points]
            lons = [p[1] for p in geo_points]
            geo_detections.append({
                "class_name": det.class_name,
                "class_id": det.class_id,
                "confidence": det.confidence,
                "is_fire": det.class_name.lower() in FIRE_CLASSES,
                "obb": True,
                "geo_polygon": [[lat, lon] for lat, lon in geo_points],
                "geo": {
                    "north": max(lats),
                    "west": min(lons),
                    "south": min(lats),
                    "east": max(lons),
                },
            })
    else:
        result = yolo_service.detect(image, use_model, confidence)
        for det in result.detections:
            nw_lat, nw_lon = pixel_to_geo(det.x1, det.y1, image.width, image.height, bounds)
            se_lat, se_lon = pixel_to_geo(det.x2, det.y2, image.width, image.height, bounds)
            geo_detections.append({
                "class_name": det.class_name,
                "class_id": det.class_id,
                "confidence": det.confidence,
                "is_fire": det.class_name.lower() in FIRE_CLASSES,
                "obb": False,
                "geo": {
                    "north": nw_lat,
                    "west": nw_lon,
                    "south": se_lat,
                    "east": se_lon,
                },
            })

    # Encode image as base64 JPEG
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=85)
    image_b64 = base64.b64encode(buf.getvalue()).decode()

    return {
        "image_base64": image_b64,
        "image_width": image.width,
        "image_height": image.height,
        "bounds": {
            "south": bounds[0],
            "west": bounds[1],
            "north": bounds[2],
            "east": bounds[3],
        },
        "geo_detections": geo_detections,
        "detection": result.model_dump(),
        "zoom": zoom,
        "center": {"lat": lat, "lon": lon},
    }
