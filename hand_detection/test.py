import cv2
import mediapipe as mp
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "hand_landmarker.task"

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

detector = mp.tasks.vision.HandLandmarker.create_from_options(
    options
)

cap = cv2.VideoCapture(0)

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

last_timestamp = -1

try:
    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = max(
            time.monotonic_ns() // 1_000_000,
            last_timestamp + 1
        )
        last_timestamp = timestamp

        result = detector.detect_for_video(
            image,
            timestamp
        )

        for i, landmarks in enumerate(result.hand_landmarks):

            points = [
                (int(lm.x * w), int(lm.y * h))
                for lm in landmarks
            ]

            for a, b in CONNECTIONS:
                cv2.line(
                    frame,
                    points[a],
                    points[b],
                    (0, 255, 0),
                    2
                )

            for idx, (x, y) in enumerate(points):
                cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)

            hand_type = result.handedness[i][0].category_name

            cv2.putText(
                frame,
                hand_type,
                points[0],
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

        cv2.putText(
            frame,
            f"Hands: {len(result.hand_landmarks)}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow("Hand Landmarks Test", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    detector.close()
    cv2.destroyAllWindows()