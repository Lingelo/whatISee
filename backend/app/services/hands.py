from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image

MODEL_PATH = str(Path(__file__).resolve().parents[2] / "models" / "gesture_recognizer.task")

# MediaPipe hand landmark connections (pairs of landmark indices)
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),       # Index
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17),             # Palm
]

MP_ENHANCED: dict[str, tuple[str, str]] = {
    "Closed_Fist": ("Fist", "✊"),
    "Open_Palm": ("Open Palm", "🖐️"),
    "Pointing_Up": ("Point Up", "☝️"),
    "Thumb_Down": ("Thumbs Down", "👎"),
    "Thumb_Up": ("Thumbs Up", "👍"),
    "Victory": ("Peace", "✌️"),
    "ILoveYou": ("I Love You", "🤟"),
}


def _is_finger_extended(landmarks: list[dict], tip: int, pip: int) -> bool:
    """Check if finger tip is above (lower y) its PIP joint."""
    return landmarks[tip]["y"] < landmarks[pip]["y"]


def _is_finger_curled(landmarks: list[dict], tip: int, pip: int) -> bool:
    """Check if finger tip is clearly below its PIP joint."""
    return landmarks[tip]["y"] > landmarks[pip]["y"] + 0.02


def _thumb_extended(landmarks: list[dict], hand_label: str) -> bool:
    tip = landmarks[4]
    mcp = landmarks[2]
    if hand_label == "Right":
        return tip["x"] < mcp["x"]
    return tip["x"] > mcp["x"]


def _distance(a: dict, b: dict) -> float:
    return ((a["x"] - b["x"]) ** 2 + (a["y"] - b["y"]) ** 2) ** 0.5


def classify_gesture_from_landmarks(landmarks: list[dict], hand_label: str, mp_gesture: str) -> tuple[str, str]:
    """Rich gesture classification from 21 landmarks. Returns (gesture, emoji).

    Strategy: trust MediaPipe ML model first, use landmark heuristics only
    for gestures MediaPipe doesn't recognize (None) or to refine ambiguous ones.
    """
    # --- Precompute finger states ---
    thumb = _thumb_extended(landmarks, hand_label)
    index = _is_finger_extended(landmarks, 8, 6)
    middle = _is_finger_extended(landmarks, 12, 10)
    ring = _is_finger_extended(landmarks, 16, 14)
    pinky = _is_finger_extended(landmarks, 20, 18)

    index_curled = _is_finger_curled(landmarks, 8, 6)
    middle_curled = _is_finger_curled(landmarks, 12, 10)
    ring_curled = _is_finger_curled(landmarks, 16, 14)
    pinky_curled = _is_finger_curled(landmarks, 20, 18)

    fingers = [thumb, index, middle, ring, pinky]
    count = sum(fingers)

    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    middle_tip = landmarks[12]
    ring_tip = landmarks[16]
    pinky_tip = landmarks[20]

    ok_dist = _distance(thumb_tip, index_tip)

    # ============================================================
    # PHASE 1: Trust MediaPipe's ML gesture when it's confident
    # ============================================================
    if mp_gesture in MP_ENHANCED:
        gesture, emoji = MP_ENHANCED[mp_gesture]

        # Refine Victory vs Crossed Fingers
        if mp_gesture == "Victory" and index and middle:
            idx_mid_dist = _distance(index_tip, middle_tip)
            if idx_mid_dist < 0.04:
                return "Crossed Fingers", "🤞"
            return "Peace", "✌️"

        # Refine ILoveYou vs Rock On
        if mp_gesture == "ILoveYou":
            return "I Love You", "🤟"

        # Refine Open_Palm vs Vulcan
        if mp_gesture == "Open_Palm" and index and middle and ring and pinky:
            mid_ring_gap = abs(middle_tip["x"] - ring_tip["x"])
            idx_mid_gap = abs(index_tip["x"] - middle_tip["x"])
            ring_pink_gap = abs(ring_tip["x"] - pinky_tip["x"])
            if mid_ring_gap > idx_mid_gap * 1.8 and mid_ring_gap > ring_pink_gap * 1.8:
                return "Vulcan", "🖖"

        # Refine Closed_Fist: check if thumb is out for thumbs up/down
        if mp_gesture == "Closed_Fist" and thumb and not index and not middle:
            if thumb_tip["y"] < landmarks[3]["y"]:
                return "Thumbs Up", "👍"
            if thumb_tip["y"] > landmarks[3]["y"]:
                return "Thumbs Down", "👎"

        return gesture, emoji

    # ============================================================
    # PHASE 2: MediaPipe said "None" — use landmark heuristics
    # ============================================================

    # OK sign: thumb + index form circle, middle+ring clearly extended
    if ok_dist < 0.045 and middle and ring and not middle_curled and not ring_curled:
        return "OK", "👌"

    # Pinch / italian: thumb + index very close, others clearly curled
    if ok_dist < 0.045 and middle_curled and ring_curled and pinky_curled:
        return "Pinch", "🤌"

    # Call me: thumb + pinky out, middle three curled
    if thumb and pinky and index_curled and middle_curled and ring_curled:
        return "Call Me", "🤙"

    # Rock On vs ILY
    if index and not middle and not ring and pinky:
        thumb_tucked = _distance(thumb_tip, landmarks[5]) < 0.08
        if thumb_tucked:
            return "Rock On", "🤘"
        return "I Love You", "🤟"

    # Thumbs up/down: only thumb visible
    if thumb and index_curled and middle_curled and ring_curled and pinky_curled:
        if thumb_tip["y"] < landmarks[3]["y"]:
            return "Thumbs Up", "👍"
        return "Thumbs Down", "👎"

    # Peace
    if index and middle and ring_curled and pinky_curled:
        idx_mid_dist = _distance(index_tip, middle_tip)
        if idx_mid_dist < 0.04:
            return "Crossed Fingers", "🤞"
        return "Peace", "✌️"

    # Three fingers
    if index and middle and ring and pinky_curled and not thumb:
        return "Three", "3️⃣"

    # Vulcan
    if index and middle and ring and pinky:
        mid_ring_gap = abs(middle_tip["x"] - ring_tip["x"])
        idx_mid_gap = abs(index_tip["x"] - middle_tip["x"])
        ring_pink_gap = abs(ring_tip["x"] - pinky_tip["x"])
        if mid_ring_gap > idx_mid_gap * 1.8 and mid_ring_gap > ring_pink_gap * 1.8:
            return "Vulcan", "🖖"

    # Point up / pointing
    if index and not middle and not ring and not pinky and not thumb:
        if index_tip["y"] < landmarks[5]["y"]:
            return "Point Up", "☝️"
        return "Pointing", "👉"

    # Gun: index + thumb
    if index and thumb and middle_curled and ring_curled and pinky_curled:
        return "Gun", "🔫"

    # Open palm
    if count == 5:
        return "Open Palm", "🖐️"

    # Four fingers
    if count == 4 and not thumb:
        return "Four", "4️⃣"

    # Fist
    if count == 0:
        return "Fist", "✊"

    # Middle finger
    if middle and index_curled and ring_curled and pinky_curled:
        return "Middle Finger", "🖕"

    # Pinky out
    if pinky and index_curled and middle_curled and ring_curled:
        return "Pinky Out", "🤙"

    # Number fallbacks
    if count == 1 and index:
        return "One", "☝️"
    if count == 2 and index and middle:
        return "Two", "✌️"
    if count == 3:
        return "Three", "3️⃣"
    if count == 4:
        return "Four", "4️⃣"

    # Fallback to MediaPipe if it recognized something
    if mp_gesture in MP_ENHANCED:
        return MP_ENHANCED[mp_gesture]

    return "Unknown", "🤚"


_recognizer_cache: dict[float, vision.GestureRecognizer] = {}


def _get_recognizer(confidence: float) -> vision.GestureRecognizer:
    if confidence not in _recognizer_cache:
        options = vision.GestureRecognizerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            num_hands=4,
            min_hand_detection_confidence=confidence,
            min_hand_presence_confidence=max(0.3, confidence - 0.1),
        )
        _recognizer_cache[confidence] = vision.GestureRecognizer.create_from_options(options)
    return _recognizer_cache[confidence]


def analyze_hands(image: Image.Image, confidence: float = 0.5) -> list[dict]:
    """Detect hands, landmarks, and gestures using MediaPipe GestureRecognizer."""
    img_array = np.array(image)
    h, w = img_array.shape[:2]

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_array)

    recognizer = _get_recognizer(confidence)
    result = recognizer.recognize(mp_image)

    if not result.hand_landmarks:
        return []

    detections = []
    for i, hand_lms in enumerate(result.hand_landmarks):
        # Handedness
        hand_label = "Right"
        hand_score = 0.0
        if result.handedness and i < len(result.handedness):
            hand_label = result.handedness[i][0].category_name
            hand_score = float(result.handedness[i][0].score)

        # Gesture
        gesture_name = "None"
        gesture_score = 0.0
        if result.gestures and i < len(result.gestures):
            gesture_name = result.gestures[i][0].category_name
            gesture_score = float(result.gestures[i][0].score)

        # Landmarks (normalized + pixel coords)
        landmarks = []
        xs, ys = [], []
        for lm in hand_lms:
            px = int(lm.x * w)
            py = int(lm.y * h)
            landmarks.append({"x": round(float(lm.x), 4), "y": round(float(lm.y), 4), "px": px, "py": py})
            xs.append(px)
            ys.append(py)

        # Rich gesture classification from landmarks + MediaPipe fallback
        gesture_display, emoji = classify_gesture_from_landmarks(landmarks, hand_label, gesture_name)

        detections.append({
            "hand": hand_label,
            "landmarks": landmarks,
            "connections": CONNECTIONS,
            "gesture": gesture_display,
            "emoji": emoji,
            "confidence": round(hand_score, 3),
            "gesture_confidence": round(gesture_score, 3),
            "bbox": {
                "x1": min(xs),
                "y1": min(ys),
                "x2": max(xs),
                "y2": max(ys),
            },
        })

    return detections
