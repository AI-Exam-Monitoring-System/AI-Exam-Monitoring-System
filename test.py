import cv2
import torch
import json
import time
import tempfile
from pathlib import Path

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "face_land_mark_detection"

sys.path.insert(0, str(MODEL_DIR))

from inference import load_trained_model, run_inference_on_image

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model, _ = load_trained_model(
    str(MODEL_DIR / "best_resnet50_landmarks.pth"),
    device
)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

last_print = 0

with tempfile.TemporaryDirectory() as tmp:
    image_path = str(Path(tmp) / "frame.jpg")

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        cv2.imwrite(image_path, frame)

        result = run_inference_on_image(
        image_path=image_path,
        model=model,
        device=device,
        padding=0.05
    )

        face = result["face_detection"]
        bbox = result["primary_face_bbox"]

        if bbox is not None:
            cv2.rectangle(
                frame,
                (int(bbox["x1"]), int(bbox["y1"])),
                (int(bbox["x2"]), int(bbox["y2"])),
                (255, 0, 0),
                2
            )
        pose = result["head_pose"]
        metrics = result["proctoring_metrics"]

        valid = (
            face["face_present"]
            and not face["used_full_frame_fallback"]
        )

        if valid:
            for point in result["landmarks_px"]:
                x = int(point["x"])
                y = int(point["y"])

                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

        features = {
            "face_present": face["face_present"],
            "face_count": face["face_count"],
            "head_direction": pose.get("head_direction") if valid else None,
            "yaw_ratio": pose.get("yaw_ratio") if valid else None,
            "pitch_ratio": pose.get("pitch_ratio") if valid else None,
            "roll_deg": pose.get("roll_deg") if valid else None,
            "avg_ear": metrics.get("avg_ear") if valid else None,
            "mouth_mar": metrics.get("mouth_mar") if valid else None
        }

        for i, (key, value) in enumerate(features.items()):
            cv2.putText(
                frame,
                f"{key}: {value}",
                (10, 25 + i * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                1
            )

        if time.time() - last_print >= 1:
            print(json.dumps(features, indent=2))
            last_print = time.time()

        cv2.imshow("Face Model Test", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        
cap.release()
cv2.destroyAllWindows()