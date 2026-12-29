import cv2
from ultralytics import YOLO
from collections import deque
import os 

# ==============================
# 1. Load YOLO Model
# ==============================

from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best.pt"

model = YOLO(str(MODEL_PATH))

# ==============================
# 2. Open Webcam
# ==============================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot open camera")
    exit()

# ==============================
# 3. Inference Settings
# ==============================
IMG_SIZE = 640

# Class IDs - verify using model.names
PHONE_CLASS_ID = 3

# Individual confidence thresholds
CLASS_THRESHOLDS = {
    0: 0.50,  # Book
    1: 0.50,  # Extra Person
    2: 0.50,  # Laptop
    3: 0.70,  # Phone
    4: 0.50   # Student
}

# Temporal filtering
WINDOW_SIZE = 5
REQUIRED_DETECTIONS = 3

phone_history = deque(maxlen=WINDOW_SIZE)

# ==============================
# 4. Main Loop
# ==============================
while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to capture frame")
        break

    # ==============================
    # 5. Run YOLO Inference
    # ==============================
    results = model.predict(
        source=frame,
        conf=0.10,  # Low global threshold; apply per-class thresholds below
        imgsz=IMG_SIZE,
        verbose=False
    )

    result = results[0]

    # ==============================
    # 6. Apply Class-Specific Filtering
    # ==============================
    filtered_boxes = []

    phone_detected = False

    for box in result.boxes:

        class_id = int(box.cls.item())
        confidence = float(box.conf.item())

        threshold = CLASS_THRESHOLDS.get(class_id, 1.0)

        if confidence >= threshold:

            filtered_boxes.append(box)

            if class_id == PHONE_CLASS_ID:
                phone_detected = True

    # ==============================
    # 7. Temporal Filtering
    # ==============================
    phone_history.append(phone_detected)

    phone_count = sum(phone_history)

    phone_alert = (
        len(phone_history) == WINDOW_SIZE
        and phone_count >= REQUIRED_DETECTIONS
    )

    # ==============================
    # 8. Draw Filtered Detections
    # ==============================
    annotated_frame = frame.copy()

    for box in filtered_boxes:

        x1, y1, x2, y2 = map(
            int, box.xyxy[0].tolist()
        )

        class_id = int(box.cls.item())
        confidence = float(box.conf.item())

        class_name = model.names[class_id]

        color = (
            (0, 0, 255)
            if class_id == PHONE_CLASS_ID
            else (0, 255, 0)
        )

        cv2.rectangle(
            annotated_frame,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        label = f"{class_name}: {confidence:.2f}"

        cv2.putText(
            annotated_frame,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    # ==============================
    # 9. Display Phone Alert
    # ==============================
    if phone_alert:

        cv2.putText(
            annotated_frame,
            "ALERT: PHONE DETECTED",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            3
        )

    # Display temporal status
    cv2.putText(
        annotated_frame,
        f"Phone Frames: {phone_count}/{WINDOW_SIZE}",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    # ==============================
    # 10. Display Webcam
    # ==============================
    cv2.imshow(
        "Online Exam Proctoring - YOLO",
        annotated_frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ==============================
# 11. Release Resources
# ==============================
cap.release()
cv2.destroyAllWindows()