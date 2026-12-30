
import cv2
import torch
import numpy as np

from pathlib import Path
from torchvision import transforms
from uniface import RetinaFace

from .mobileone import mobileone_s0


BASE_DIR = Path(__file__).resolve().parent


class GazeDetector:

    def __init__(self, model_path=None):

        if model_path is None:
            model_path = BASE_DIR / "mobileone_s0.pt"

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = mobileone_s0(
            pretrained=False,
            num_classes=90,
            inference_mode=True
        )

        state_dict = torch.load(
            model_path,
            map_location=self.device,
            weights_only=True
        )

        self.model.load_state_dict(state_dict)

        self.model.to(self.device)
        self.model.eval()

        self.face_detector = RetinaFace()

        self.indices = torch.arange(
            90,
            dtype=torch.float32,
            device=self.device
        )

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(448),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])


    @torch.inference_mode()
    def predict(self, frame, face_bbox=None):

        h, w = frame.shape[:2]

        # Detect face if bbox is not provided
        if face_bbox is None:

            faces = self.face_detector.detect(frame)

            if len(faces) == 0:
                return None

            face = max(
                faces,
                key=lambda f: (
                    (f.bbox[2] - f.bbox[0])
                    * (f.bbox[3] - f.bbox[1])
                )
            )

            face_bbox = face.bbox

        x1, y1, x2, y2 = map(int, face_bbox[:4])

        # Clip bbox to frame boundaries
        x1 = max(0, min(x1, w))
        y1 = max(0, min(y1, h))
        x2 = max(0, min(x2, w))
        y2 = max(0, min(y2, h))

        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            return None

        rgb = cv2.cvtColor(
            crop,
            cv2.COLOR_BGR2RGB
        )

        tensor = (
            self.transform(rgb)
            .unsqueeze(0)
            .to(self.device)
        )

        # Model inference
        yaw_logits, pitch_logits = self.model(tensor)

        yaw_probs = torch.softmax(
            yaw_logits, dim=1
        )

        pitch_probs = torch.softmax(
            pitch_logits, dim=1
        )

        # Decode 90 bins into degrees
        yaw_deg = (
            torch.sum(yaw_probs * self.indices, dim=1)
            * 4 - 180
        ).item()

        pitch_deg = (
            torch.sum(pitch_probs * self.indices, dim=1)
            * 4 - 180
        ).item()

        yaw_rad = np.radians(yaw_deg)
        pitch_rad = np.radians(pitch_deg)

        # 3D gaze direction
        dx = -np.cos(pitch_rad) * np.sin(yaw_rad)
        dy = -np.sin(pitch_rad)
        dz = -np.cos(pitch_rad) * np.cos(yaw_rad)

        # Approximate gaze origin
        origin = [
            (x1 + x2) / 2,
            (y1 + y2) / 2
        ]

        return {
            "gaze_yaw": float(yaw_deg),
            "gaze_pitch": float(pitch_deg),

            "gaze_vector": [
                float(dx),
                float(dy),
                float(dz)
            ],

            "gaze_origin": origin,

            "face_bbox": [
                x1, y1, x2, y2
            ]
        }
