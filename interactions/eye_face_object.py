"""Image-plane gaze candidates assisted by same-face landmarks.

Head pose is supporting context, not a substitute for gaze or a 3D target test.
None means the observation is unavailable; zero means no estimated interaction.
"""
import numpy as np

from .eye_object import extract_eye_object_features


def extract_eye_face_object_features(gaze, face, objects):
    valid = bool(
        face and face["face_detection"]["face_present"]
        and face.get("num_landmarks") == 68
        and face.get("head_pose", {}).get("pose_reliable")
    )
    closed = face["proctoring_metrics"].get("eyes_closed_flag") if valid else None
    assisted = dict(gaze) if gaze is not None else None
    if assisted is not None and valid:
        eyes = [p for p in face["landmarks_px"] if 36 <= p["id"] < 48]
        assisted["gaze_origin"] = np.mean(
            [[p["x"], p["y"]] for p in eyes], axis=0
        ).tolist()

    features, details = extract_eye_object_features(assisted, objects)
    if closed:
        features = {key: 0 for key in features}
        details = []

    features.update({
        "face_landmarks_available": int(valid),
        "eyes_closed": int(closed) if closed is not None else None,
        "head_direction": face["head_pose"].get("head_direction") if valid else None,
        "head_supports_gaze_target": None,
    })
    if valid and details:
        pose = face["head_pose"]
        x, y = assisted["gaze_origin"]
        box = details[0]["bbox"]
        # Only directional consistency in image coordinates; center is neutral.
        dx = (box[0] + box[2]) / 2 - x
        dy = (box[1] + box[3]) / 2 - y
        horizontal = pose["horizontal_direction"]
        vertical = pose["vertical_direction"]
        axes = []
        if horizontal in ("left", "right"):
            axes.append(dx < 0 if horizontal == "left" else dx > 0)
        if vertical in ("up", "down"):
            axes.append(dy < 0 if vertical == "up" else dy > 0)
        features["head_supports_gaze_target"] = int(all(axes)) if axes else None
        details[0]["head_supports_target"] = features["head_supports_gaze_target"]
    return features, details, assisted
