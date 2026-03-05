import numpy as np
from PIL import Image
from deepface import DeepFace


def analyze_emotions(image: Image.Image) -> list[dict]:
    """Detect faces and analyze emotions in an image.

    Returns list of dicts with keys:
      - x1, y1, x2, y2 (face bounding box)
      - dominant_emotion (str)
      - emotions (dict of emotion -> score 0-100)
      - confidence (float, face detection confidence)
    """
    img_array = np.array(image)

    try:
        results = DeepFace.analyze(
            img_path=img_array,
            actions=["emotion"],
            enforce_detection=False,
            silent=True,
        )
    except Exception:
        return []

    if not isinstance(results, list):
        results = [results]

    detections = []
    for face in results:
        region = face.get("region", {})
        x = region.get("x", 0)
        y = region.get("y", 0)
        w = region.get("w", 0)
        h = region.get("h", 0)

        # Skip if no real face detected (deepface returns a dummy region)
        face_confidence = face.get("face_confidence", 0)
        if face_confidence < 0.5:
            continue

        # Convert numpy types to native Python for JSON serialization
        emotions_raw = face.get("emotion", {})
        emotions = {k: round(float(v), 2) for k, v in emotions_raw.items()}

        detections.append({
            "x1": int(x),
            "y1": int(y),
            "x2": int(x + w),
            "y2": int(y + h),
            "dominant_emotion": face.get("dominant_emotion", "unknown"),
            "emotions": emotions,
            "confidence": round(float(face_confidence), 3),
        })

    return detections
