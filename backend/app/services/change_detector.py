import base64
import io

import cv2
import numpy as np
from PIL import Image

from app.models.schemas import ChangeDetectionResult
from app.services.yolo import yolo_service


class ChangeDetectorService:
    """Detect changes between two images of the same area."""

    def detect_changes(
        self,
        image_before: Image.Image,
        image_after: Image.Image,
        threshold: int = 30,
        model_name: str | None = None,
    ) -> ChangeDetectionResult:
        # Resize to same dimensions
        w = min(image_before.width, image_after.width)
        h = min(image_before.height, image_after.height)
        img_a = np.array(image_before.resize((w, h)))
        img_b = np.array(image_after.resize((w, h)))

        # Convert to grayscale and compute absolute difference
        gray_a = cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY)
        gray_b = cv2.cvtColor(img_b, cv2.COLOR_RGB2GRAY)

        diff = cv2.absdiff(gray_a, gray_b)
        _, change_mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        change_mask = cv2.morphologyEx(change_mask, cv2.MORPH_CLOSE, kernel)
        change_mask = cv2.morphologyEx(change_mask, cv2.MORPH_OPEN, kernel)

        changed_pct = (np.count_nonzero(change_mask) / change_mask.size) * 100

        # Encode mask as base64 PNG
        mask_img = Image.fromarray(change_mask)
        buf = io.BytesIO()
        mask_img.save(buf, format="PNG")
        mask_b64 = base64.b64encode(buf.getvalue()).decode()

        # Run object detection on both images
        det_before = yolo_service.detect(image_before, model_name)
        det_after = yolo_service.detect(image_after, model_name)

        return ChangeDetectionResult(
            changed_pixels_pct=round(changed_pct, 2),
            change_mask_base64=mask_b64,
            detections_before=det_before.detections,
            detections_after=det_after.detections,
        )


change_detector_service = ChangeDetectorService()
