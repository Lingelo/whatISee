from pydantic import BaseModel


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str


class DetectionResult(BaseModel):
    image_width: int
    image_height: int
    detections: list[BoundingBox]
    model_name: str
    inference_time_ms: float


class OBBDetection(BaseModel):
    """Oriented Bounding Box — 4 corner points (x,y) + metadata."""
    points: list[list[float]]  # [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
    confidence: float
    class_id: int
    class_name: str


class OBBDetectionResult(BaseModel):
    image_width: int
    image_height: int
    detections: list[OBBDetection]
    model_name: str
    inference_time_ms: float


class TrainRequest(BaseModel):
    dataset_path: str
    model_base: str = "yolov8n.pt"
    epochs: int = 50
    imgsz: int = 640
    batch: int = 16
    name: str = "custom_train"


class TrainStatus(BaseModel):
    task_id: str
    status: str  # pending, running, completed, failed
    epoch: int = 0
    total_epochs: int = 0
    metrics: dict = {}


class FIRMSHotspot(BaseModel):
    latitude: float
    longitude: float
    brightness: float
    confidence: str
    acq_date: str
    acq_time: str
    satellite: str


class FireWatchResult(BaseModel):
    hotspots: list[FIRMSHotspot]
    total: int
    source: str


class ChangeDetectionResult(BaseModel):
    changed_pixels_pct: float
    change_mask_base64: str
    detections_before: list[BoundingBox]
    detections_after: list[BoundingBox]
