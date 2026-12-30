import cv2
import json
import time
import os

from object_detection.inference import ObjectDetector
from hand_detection.inference import HandDetector
from eye_gaze_detection.inference import GazeDetector
from face_land_mark_detection.inference import FaceLandmarkDetector

from interactions.hand_object import (
    extract_hand_object_features
)

from interactions.eye_face_object import (
    extract_eye_face_object_features
)


# ====================================
# 1. Initialize Models
# ====================================

object_detector = ObjectDetector()
hand_detector = HandDetector()
gaze_detector = GazeDetector()
face_detector = FaceLandmarkDetector()


# ====================================
# 2. Webcam
# ====================================

def open_webcam(index=0):
    backends = (
        [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        if os.name == "nt" else [cv2.CAP_ANY]
    )
    for backend in backends:
        camera = cv2.VideoCapture(index, backend)
        if camera.isOpened():
            for _ in range(20):
                ok, frame = camera.read()
                if ok and frame is not None and frame.size:
                    print(f"Camera {index} ready ({camera.getBackendName()})")
                    return camera
                time.sleep(0.1)
        camera.release()
    raise RuntimeError(
        f"Cannot read from webcam {index}. Close other camera apps, "
        "check Windows camera permissions and the camera connection."
    )


cap = None

last_print = 0

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


try:

    cap = open_webcam()

    while True:

        ret, frame = cap.read()

        if not ret or frame is None or not frame.size:
            raise RuntimeError("Webcam stopped returning frames. Check the camera connection.")

        # ==============================
        # 3. Model Inference
        # ==============================

        objects = object_detector.predict(frame)

        hands = hand_detector.predict(frame)

        gaze = gaze_detector.predict(frame)
        face = face_detector.predict(
            frame, face_bbox=gaze["face_bbox"] if gaze is not None else None
        )


        # ==============================
        # 4. Hand-Object Interaction
        # ==============================

        hand_features, hand_details = (
            extract_hand_object_features(
                hands,
                objects
            )
        )


        # ==============================
        # 5. Eye-Object Interaction
        # ==============================

        eye_features, eye_details, gaze = (
            extract_eye_face_object_features(
                gaze,
                face,
                objects
            )
        )


        # ==============================
        # 6. Feature Fusion
        # ==============================

        features = {
            **hand_features,
            **eye_features,

            "hand_count": len(hands),

            "gaze_yaw": (
                gaze["gaze_yaw"] if gaze else None
            ),

            "gaze_pitch": (
                gaze["gaze_pitch"] if gaze else None
            )
        }

        annotated = frame.copy()
        for point in face["landmarks_px"]:
            cv2.circle(annotated, (int(point["x"]), int(point["y"])),
                       1, (0, 255, 0), -1)


        # ==============================
        # 7. Draw Object Bounding Boxes
        # ==============================

        for obj in objects:

            x1, y1, x2, y2 = obj["bbox"]

            color = (0, 255, 0)

            # Highlight gaze target
            if any(
                detail["bbox"] == obj["bbox"]
                for detail in eye_details
            ):
                color = (255, 0, 255)

            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            label = (
                f"{obj['class_name']}: "
                f"{obj['confidence']:.2f}"
            )

            cv2.putText(
                annotated,
                label,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )


        # ==============================
        # 8. Draw Hand Landmarks
        # ==============================

        for hand in hands:

            points = hand["points"].astype(int)

            for a, b in CONNECTIONS:

                cv2.line(
                    annotated,
                    tuple(points[a]),
                    tuple(points[b]),
                    (0, 255, 255),
                    2
                )

            for x, y in points:

                cv2.circle(
                    annotated,
                    (int(x), int(y)),
                    3,
                    (0, 0, 255),
                    -1
                )


        # ==============================
        # 9. Draw Eye Gaze
        # ==============================

        if gaze is not None:

            origin = tuple(
                map(int, gaze["gaze_origin"])
            )

            dx, dy, dz = gaze["gaze_vector"]

            length = 150

            endpoint = (
                int(origin[0] + dx * length),
                int(origin[1] + dy * length)
            )

            cv2.arrowedLine(
                annotated,
                origin,
                endpoint,
                (255, 0, 255),
                3,
                tipLength=0.2
            )


        # ==============================
        # 10. Display Features
        # ==============================

        for i, (key, value) in enumerate(
            features.items()
        ):

            color = (
                (0, 0, 255)
                if value == 1 and key.endswith("interaction")
                else (255, 255, 0)
            )

            if isinstance(value, float):
                value = round(value, 2)

            cv2.putText(
                annotated,
                f"{key}: {value}",
                (10, 25 + i * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )


        # ==============================
        # 11. Print Features
        # ==============================

        if time.monotonic() - last_print >= 1:

            print(json.dumps(features, indent=2))

            last_print = time.monotonic()


        # ==============================
        # 12. Display Webcam
        # ==============================

        cv2.imshow(
            "Exam Monitoring System",
            annotated
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


finally:

    if cap is not None:
        cap.release()
    hand_detector.close()
    cv2.destroyAllWindows()
