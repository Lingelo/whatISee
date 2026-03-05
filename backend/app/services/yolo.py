import time
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

from app.config import settings
from app.models.schemas import BoundingBox, DetectionResult, OBBDetection, OBBDetectionResult


# Standard Ultralytics models that can be auto-downloaded
STANDARD_MODELS = ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"]
# OBB models pretrained on DOTA (aerial/satellite imagery)
OBB_MODELS = ["yolov8n-obb.pt", "yolov8s-obb.pt", "yolov8m-obb.pt"]


class YOLOService:
    def __init__(self):
        self._models: dict[str, YOLO] = {}
        self._downloading: set[str] = set()

    def _get_model(self, model_name: str) -> YOLO:
        if model_name not in self._models:
            model_path = settings.models_dir / model_name
            if not model_path.exists():
                # Ultralytics auto-downloads standard models
                model_path = model_name
            self._downloading.add(model_name)
            try:
                self._models[model_name] = YOLO(str(model_path))
            finally:
                self._downloading.discard(model_name)
        return self._models[model_name]

    def download_model(self, model_name: str) -> None:
        """Download and load a model (makes it ready)."""
        self._get_model(model_name)

    def detect(
        self,
        image: Image.Image,
        model_name: str | None = None,
        confidence: float | None = None,
    ) -> DetectionResult:
        model_name = model_name or settings.default_model
        conf = confidence or settings.confidence_threshold
        model = self._get_model(model_name)

        start = time.perf_counter()
        results = model.predict(
            source=np.array(image),
            conf=conf,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000

        detections = []
        for result in results:
            names = result.names
            for box in result.boxes:
                cls_id = int(box.cls[0])
                detections.append(
                    BoundingBox(
                        x1=float(box.xyxy[0][0]),
                        y1=float(box.xyxy[0][1]),
                        x2=float(box.xyxy[0][2]),
                        y2=float(box.xyxy[0][3]),
                        confidence=float(box.conf[0]),
                        class_id=cls_id,
                        class_name=names[cls_id],
                    )
                )

        return DetectionResult(
            image_width=image.width,
            image_height=image.height,
            detections=detections,
            model_name=model_name,
            inference_time_ms=round(elapsed_ms, 2),
        )

    @staticmethod
    def is_obb_model(model_name: str) -> bool:
        return "-obb" in model_name

    def detect_obb(
        self,
        image: Image.Image,
        model_name: str | None = None,
        confidence: float | None = None,
    ) -> OBBDetectionResult:
        model_name = model_name or "yolov8n-obb.pt"
        conf = confidence or settings.confidence_threshold
        model = self._get_model(model_name)

        start = time.perf_counter()
        results = model.predict(
            source=np.array(image),
            conf=conf,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000

        detections = []
        for result in results:
            names = result.names
            if result.obb is None:
                continue
            for obb in result.obb:
                cls_id = int(obb.cls[0])
                # xyxyxyxy gives 4 corner points as shape (1, 4, 2)
                corners = obb.xyxyxyxy[0].tolist()
                detections.append(
                    OBBDetection(
                        points=corners,
                        confidence=float(obb.conf[0]),
                        class_id=cls_id,
                        class_name=names[cls_id],
                    )
                )

        return OBBDetectionResult(
            image_width=image.width,
            image_height=image.height,
            detections=detections,
            model_name=model_name,
            inference_time_ms=round(elapsed_ms, 2),
        )

    def detect_from_bytes(
        self,
        image_bytes: bytes,
        model_name: str | None = None,
        confidence: float | None = None,
    ) -> DetectionResult:
        import io

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        return self.detect(image, model_name, confidence)

    def list_models(self) -> list[dict]:
        models = []
        local_files = set()
        if settings.models_dir.exists():
            local_files = {f.name for f in settings.models_dir.glob("*.pt")}

        all_names = local_files | set(STANDARD_MODELS) | set(OBB_MODELS)

        for name in sorted(all_names):
            is_loaded = name in self._models
            is_local = name in local_files
            is_downloading = name in self._downloading
            models.append({
                "name": name,
                "ready": is_loaded,
                "downloaded": is_local or is_loaded,
                "downloading": is_downloading,
            })
        return models


yolo_service = YOLOService()
