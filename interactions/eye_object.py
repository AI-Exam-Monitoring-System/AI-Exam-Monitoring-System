
import numpy as np


OBJECT_CLASSES = {
    0: "book",
    2: "laptop",
    3: "phone"
}


def ray_box_intersection(origin, direction, bbox):

    origin = np.asarray(origin, dtype=float)
    direction = np.asarray(direction, dtype=float)

    x1, y1, x2, y2 = bbox

    bounds_min = np.array([x1, y1], dtype=float)
    bounds_max = np.array([x2, y2], dtype=float)

    # Origin inside bbox is ambiguous
    if np.all(origin >= bounds_min) and np.all(
        origin <= bounds_max
    ):
        return None

    t_min = 0.0
    t_max = float("inf")

    for axis in range(2):

        if abs(direction[axis]) < 1e-8:

            if (
                origin[axis] < bounds_min[axis]
                or origin[axis] > bounds_max[axis]
            ):
                return None

            continue

        t1 = (
            bounds_min[axis] - origin[axis]
        ) / direction[axis]

        t2 = (
            bounds_max[axis] - origin[axis]
        ) / direction[axis]

        t_min = max(t_min, min(t1, t2))
        t_max = min(t_max, max(t1, t2))

        if t_min > t_max:
            return None

    return t_min


def extract_eye_object_features(gaze, objects):

    features = {
        "eye_obj_interaction": None,
        "eye_phone_interaction": None,
        "eye_book_interaction": None,
        "eye_laptop_interaction": None
    }

    details = []

    if gaze is None:
        return features, details

    origin = np.asarray(
        gaze["gaze_origin"], dtype=float
    )

    # Project the gaze vector onto the image plane
    direction = np.asarray(
        gaze["gaze_vector"][:2],
        dtype=float
    )

    magnitude = np.linalg.norm(direction)

    # Gaze nearly perpendicular to the image plane
    if magnitude < 0.10:
        return features, details

    direction /= magnitude

    features = {
        key: 0 for key in features
    }

    candidates = []

    for obj in objects:

        class_id = obj["class_id"]

        if class_id not in OBJECT_CLASSES:
            continue

        object_name = OBJECT_CLASSES[class_id]

        distance = ray_box_intersection(
            origin,
            direction,
            obj["bbox"]
        )

        if distance is not None:

            candidates.append({
                "object": object_name,
                "distance": float(distance),
                "bbox": obj["bbox"]
            })

    # Select the first object intersected by the ray
    if candidates:

        closest = min(
            candidates,
            key=lambda item: item["distance"]
        )

        object_name = closest["object"]

        features["eye_obj_interaction"] = 1

        features[
            f"eye_{object_name}_interaction"
        ] = 1

        details.append(closest)

    return features, details
