import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / ".deps"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
os.environ.setdefault("UNIFACE_CACHE_DIR", str(ROOT / ".uniface"))

import cv2
from object_detection.inference import ObjectDetector
from hand_detection.inference import HandDetector
from eye_gaze_detection.inference import GazeDetector
from face_land_mark_detection.inference import FaceLandmarkDetector
from interactions.hand_object import extract_hand_object_features
from interactions.eye_face_object import extract_eye_face_object_features

objects_model = ObjectDetector()
hands_model = HandDetector()
gaze_model = GazeDetector()
face_model = FaceLandmarkDetector()

cap = None
try:
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        cap = cv2.VideoCapture(0, backend)
        if cap.isOpened():
            break
        cap.release()
    if not cap or not cap.isOpened():
        raise RuntimeError("Could not open camera")
    for index in range(3):
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("Camera opened but returned no frame")
        start = time.perf_counter()
        objects = objects_model.predict(frame)
        hands = hands_model.predict(frame)
        gaze = gaze_model.predict(frame)
        face = face_model.predict(frame, face_bbox=gaze["face_bbox"] if gaze is not None else None)
        hand_features, _ = extract_hand_object_features(hands, objects)
        eye_features, _, _ = extract_eye_face_object_features(gaze, face, objects)
        print(f"Frame {index + 1}: {[(obj['class_name'], round(obj['confidence'], 2)) for obj in objects]}, "
              f"hands={len(hands)}, landmarks={face['num_landmarks']}, gaze={gaze is not None}, "
              f"head={eye_features['head_direction']}, duration={time.perf_counter() - start:.3f}s", flush=True)
        print("  hand", hand_features, "eye", eye_features, flush=True)
finally:
    if cap is not None:
        cap.release()
    hands_model.close()
