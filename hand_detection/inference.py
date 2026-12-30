
import cv2
import time
import mediapipe as mp
import numpy as np

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


class HandDetector:

    def __init__(self, model_path=None):

        if model_path is None:
            model_path = BASE_DIR / "hand_landmarker.task"

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(model_path)
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.detector = (
            mp.tasks.vision.HandLandmarker
            .create_from_options(options)
        )

        self.last_timestamp = -1

    def predict(self, frame):

        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = max(
            time.monotonic_ns() // 1_000_000,
            self.last_timestamp + 1
        )

        self.last_timestamp = timestamp

        result = self.detector.detect_for_video(
            image,
            timestamp
        )

        hands = []

        for i, landmarks in enumerate(
            result.hand_landmarks
        ):

            points = np.array([
                [lm.x * w, lm.y * h]
                for lm in landmarks
            ])

            hand_type = (
                result.handedness[i][0]
                .category_name.lower()
            )

            hands.append({
                "type": hand_type,
                "points": points
            })

        return hands

    def close(self):

        self.detector.close()
