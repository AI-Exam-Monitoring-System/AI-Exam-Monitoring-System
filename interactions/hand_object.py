
import numpy as np


FINGERTIPS = [4, 8, 12, 16, 20]

OBJECT_CLASSES = {
    0: "book",
    2: "laptop",
    3: "phone"
}


def point_box_distance(point, bbox):

    x, y = point
    x1, y1, x2, y2 = bbox

    dx = max(x1 - x, 0, x - x2)
    dy = max(y1 - y, 0, y - y2)

    return float(np.hypot(dx, dy))


def calculate_interaction(
    hand_landmarks,
    object_bbox,
    distance_threshold=0.15,
    min_fingers=2
):

    points = np.asarray(hand_landmarks, dtype=float)

    if points.shape != (21, 2):
        raise ValueError("Expected 21 hand landmarks")

    palm_width = max(
        np.linalg.norm(points[5] - points[17]),
        1.0
    )

    distances = np.array([
        point_box_distance(points[i], object_bbox)
        for i in FINGERTIPS
    ])

    normalized_distances = distances / palm_width

    nearby_fingers = int(
        np.sum(normalized_distances <= distance_threshold)
    )

    return {
        "interaction": int(nearby_fingers >= min_fingers),
        "nearby_fingers": nearby_fingers,
        "min_distance": float(np.min(normalized_distances))
    }


def extract_hand_object_features(hands, objects):

    features = {
        "hand_obj_interaction": 0,
        "phone_interaction": 0,
        "book_interaction": 0,
        "laptop_interaction": 0
    }

    details = []

    for hand in hands:

        for obj in objects:

            class_id = obj["class_id"]

            if class_id not in OBJECT_CLASSES:
                continue

            object_name = OBJECT_CLASSES[class_id]

            result = calculate_interaction(
                hand["points"],
                obj["bbox"]
            )

            details.append({
                "hand": hand["type"],
                "object": object_name,
                **result
            })

            if result["interaction"]:

                features[f"{object_name}_interaction"] = 1

                features["hand_obj_interaction"] = 1

    return features, details
