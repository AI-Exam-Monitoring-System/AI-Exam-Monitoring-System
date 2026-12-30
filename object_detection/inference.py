
from pathlib import Path
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent


class ObjectDetector:

    def __init__(self, model_path=None):

        if model_path is None:
            model_path = BASE_DIR / "best.pt"

        self.model = YOLO(str(model_path))

        self.thresholds = {
            0: 0.50,  # Book
            1: 0.50,  # Extra Person
            2: 0.50,  # Laptop
            3: 0.70,  # Phone
            4: 0.50   # Student
        }

        print("YOLO Classes:", self.model.names)

    def predict(self, frame):

        result = self.model.predict(
            source=frame,
            conf=0.10,
            imgsz=640,
            verbose=False
        )[0]

        objects = []

        for box in result.boxes:

            class_id = int(box.cls.item())
            confidence = float(box.conf.item())

            threshold = self.thresholds.get(
                class_id, 1.0
            )

            if confidence < threshold:
                continue

            bbox = list(
                map(int, box.xyxy[0].tolist())
            )

            objects.append({
                "class_id": class_id,
                "class_name": self.model.names[class_id],
                "confidence": confidence,
                "bbox": bbox
            })

        return objects
