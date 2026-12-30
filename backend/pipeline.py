"""Adapter for the reference detector pipeline."""
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE = PROJECT_ROOT if (PROJECT_ROOT / "object_detection").is_dir() else PROJECT_ROOT / "reference-exam-monitoring"


class MonitoringPipeline:
    def __init__(self):
        sys.path.insert(0, str(REFERENCE))
        sys.path.append(str(REFERENCE / ".deps"))
        config = REFERENCE / ".ultralytics"
        (config / "Ultralytics").mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(config))
        os.environ.setdefault("UNIFACE_CACHE_DIR", str(REFERENCE / ".uniface"))

        from object_detection.inference import ObjectDetector
        from hand_detection.inference import HandDetector
        from eye_gaze_detection.inference import GazeDetector
        from face_land_mark_detection.inference import FaceLandmarkDetector
        from interactions.hand_object import extract_hand_object_features
        from interactions.eye_face_object import extract_eye_face_object_features

        self.objects = ObjectDetector()
        self.hands = HandDetector()
        self.gaze = GazeDetector()
        self.face = FaceLandmarkDetector()
        self.hand_features = extract_hand_object_features
        self.eye_features = extract_eye_face_object_features

    def predict(self, frame):
        start = time.perf_counter()
        objects = self.objects.predict(frame)
        hands = self.hands.predict(frame)
        faces = list(self.gaze.face_detector.detect(frame))
        boxes = [list(map(int, face.bbox[:4])) for face in faces]
        primary = max(boxes, key=lambda box: (box[2] - box[0]) * (box[3] - box[1])) if boxes else None
        gaze = self.gaze.predict(frame, face_bbox=primary) if primary else None
        face = self.face.predict(frame, face_bbox=primary)
        if not boxes and face["face_detection"]["face_present"]:
            box = face["primary_face_bbox"]
            boxes = [[int(box[key]) for key in ("x1", "y1", "x2", "y2")]]
        hand_features, _ = self.hand_features(hands, objects)
        eye_features, _, gaze = self.eye_features(gaze, face, objects)
        head = face.get("head_pose", {})
        return {
            "objects": objects,
            "faces": [{"bbox": box} for box in boxes],
            "landmarks": face["landmarks_px"],
            "hands": [{"type": hand["type"], "points": hand["points"].tolist()} for hand in hands],
            "head": head or None,
            "gaze": gaze,
            "features": {**hand_features, **eye_features},
            "width": frame.shape[1],
            "height": frame.shape[0],
            "processing_ms": round((time.perf_counter() - start) * 1000),
        }

    def close(self):
        self.hands.close()


def decode_image(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
