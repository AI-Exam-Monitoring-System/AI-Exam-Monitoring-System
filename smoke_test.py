import os
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / ".deps"))
(ROOT / ".ultralytics" / "Ultralytics").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
os.environ.setdefault("UNIFACE_CACHE_DIR", str(ROOT / ".uniface"))
from object_detection.inference import ObjectDetector
from hand_detection.inference import HandDetector
from face_land_mark_detection.inference import FaceLandmarkDetector
from interactions.hand_object import extract_hand_object_features

frame = np.zeros((480, 640, 3), dtype=np.uint8)
for name, constructor in [
    ("objects", ObjectDetector),
    ("hands", HandDetector),
    ("landmarks", FaceLandmarkDetector),
]:
    start = time.perf_counter()
    detector = constructor()
    print(f"{name}: loaded in {time.perf_counter() - start:.2f}s", flush=True)
    start = time.perf_counter()
    if name == "landmarks":
        result = detector.predict(frame, face_bbox=[200, 100, 400, 350])
        print(f"{name}: {result['num_landmarks']} outputs (synthetic bounding box), {time.perf_counter() - start:.2f}s", flush=True)
    else:
        result = detector.predict(frame)
        print(f"{name}: {len(result)} detections on blank frame, {time.perf_counter() - start:.2f}s", flush=True)
    if hasattr(detector, "close"):
        detector.close()

from eye_gaze_detection.inference import GazeDetector
from interactions.eye_face_object import extract_eye_face_object_features
gaze_detector = GazeDetector()
print("gaze: loaded successfully", flush=True)
print("gaze without face:", gaze_detector.predict(frame), flush=True)
gaze = gaze_detector.predict(frame, face_bbox=[200, 100, 400, 350])
print("gaze with synthetic bbox:", gaze, flush=True)
features, details, _ = extract_eye_face_object_features(gaze, result, [])
print("interaction features:", features, flush=True)
