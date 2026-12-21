import os
import math
import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
from torchvision import transforms

from model import FacialLandmarkCNN

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
FACE_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def euclidean_dist(p1, p2) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _run_cascade(gray: np.ndarray, xml_name: str, scale_factor: float, min_neighbors: int):
    cascade_path = os.path.join(cv2.data.haarcascades, xml_name)
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        return []
    boxes = cascade.detectMultiScale(
        gray, scaleFactor=scale_factor, minNeighbors=min_neighbors, minSize=(32, 32)
    )
    return [(int(x), int(y), int(x + w), int(y + h)) for (x, y, w, h) in boxes]


def _filter_plausible_faces(boxes, img_w: int, img_h: int, min_ratio: float = 0.14):

    min_dim = min(img_w, img_h) * min_ratio
    valid = [
        (x1, y1, x2, y2)
        for (x1, y1, x2, y2) in boxes
        if (x2 - x1) >= min_dim and (y2 - y1) >= min_dim
    ]
    valid.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    return valid


def detect_faces_opencv(rgb_image: np.ndarray):

    img_h, img_w = rgb_image.shape[:2]
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    eq_gray = cv2.equalizeHist(gray)

    stages = [
        ("haarcascade_frontalface_default.xml", gray, 1.12, 5),
        ("haarcascade_frontalface_alt2.xml", gray, 1.10, 4),
        ("haarcascade_frontalface_default.xml", eq_gray, 1.10, 4),
        ("haarcascade_frontalface_alt2.xml", eq_gray, 1.10, 4),
    ]

    for xml_name, target_gray, sf, mn in stages:
        boxes = _run_cascade(target_gray, xml_name, scale_factor=sf, min_neighbors=mn)
        plausible = _filter_plausible_faces(boxes, img_w, img_h, min_ratio=0.14)
        if plausible:
            return plausible
    return []


def compute_ear(eye_pts: np.ndarray) -> float:

    v1 = euclidean_dist(eye_pts[1], eye_pts[5])
    v2 = euclidean_dist(eye_pts[2], eye_pts[4])
    h = euclidean_dist(eye_pts[0], eye_pts[3])
    return 0.0 if h < 1e-6 else (v1 + v2) / (2.0 * h)


def compute_mar(mouth_pts: np.ndarray) -> float:

    v1 = euclidean_dist(mouth_pts[1], mouth_pts[7])
    v2 = euclidean_dist(mouth_pts[2], mouth_pts[6])
    v3 = euclidean_dist(mouth_pts[3], mouth_pts[5])
    h = euclidean_dist(mouth_pts[0], mouth_pts[4])
    return 0.0 if h < 1e-6 else (v1 + v2 + v3) / (3.0 * h)


def _classify_pose_axes(pts_68: np.ndarray):
    left_eye = pts_68[36:42].mean(axis=0)
    right_eye = pts_68[42:48].mean(axis=0)

    roll_deg = round(
        math.degrees(math.atan2(right_eye[1] - left_eye[1], max(1e-6, right_eye[0] - left_eye[0]))),
        2,
    )
    yaw_ratio = round(
        max(1e-6, euclidean_dist(pts_68[30], pts_68[0]))
        / max(1e-6, euclidean_dist(pts_68[30], pts_68[16])),
        3,
    )
    pitch_ratio = round(
        euclidean_dist(pts_68[30], pts_68[8]) / max(1e-6, euclidean_dist(pts_68[27], pts_68[8])),
        3,
    )

    h_dir = "left" if yaw_ratio < 0.80 else ("right" if yaw_ratio > 1.25 else "center")
    v_dir = "up" if pitch_ratio < 0.45 else ("down" if pitch_ratio > 0.72 else "center")
    if abs(roll_deg) > 12.0:
        t_dir = "tilted_right" if roll_deg > 0 else "tilted_left"
    else:
        t_dir = "level"

    return h_dir, v_dir, t_dir, roll_deg, yaw_ratio, pitch_ratio


def estimate_head_pose(pts_68: np.ndarray, reliable_face: bool = True) -> dict:

    h_dir, v_dir, t_dir, roll_deg, yaw_ratio, pitch_ratio = _classify_pose_axes(pts_68)

    if not reliable_face:
        direction = "unknown_no_face"
    elif h_dir != "center":
        direction = f"{h_dir} ({v_dir})" if v_dir != "center" else h_dir
    elif v_dir != "center":
        direction = v_dir
    elif t_dir != "level":
        direction = t_dir
    else:
        direction = "forward_center"

    return {
        "head_direction": direction,
        "horizontal_direction": h_dir,
        "vertical_direction": v_dir,
        "tilt_direction": t_dir,
        "roll_deg": roll_deg,
        "yaw_ratio": yaw_ratio,
        "pitch_ratio": pitch_ratio,
        "pose_reliable": bool(reliable_face),
    }


def load_trained_model(checkpoint_path: str, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    model = FacialLandmarkCNN(
        num_outputs=ckpt.get("num_outputs", 136),
        backbone_name=ckpt.get("backbone_name", "resnet50"),
        pretrained=False,
        dropout_rate=0.3,
        use_spatial_attention=ckpt.get("use_spatial_attention", False),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def _select_face_box(detected_faces, bbox_hint, img_w: int, img_h: int):
    if detected_faces:
        x1, y1, x2, y2 = detected_faces[0]
        return True, (x1, y1, x2, y2), "opencv_detector", False
    if bbox_hint is not None:
        return True, bbox_hint, "bbox_hint_fallback", False
    return False, (0.0, 0.0, float(img_w), float(img_h)), "full_frame_fallback", True


def _expand_crop_box(box, img_w: int, img_h: int, padding: float):
    x1, y1, x2, y2 = box
    box_w, box_h = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx1 = max(0.0, x1 - box_w * padding)
    cy1 = max(0.0, y1 - box_h * padding)
    cx2 = min(float(img_w), x2 + box_w * padding)
    cy2 = min(float(img_h), y2 + box_h * padding)
    return cx1, cy1, cx2, cy2, max(1.0, cx2 - cx1), max(1.0, cy2 - cy1)


def _save_visualization(image: Image.Image, detected_faces, crop_box, used_fallback: bool, pts_orig, save_path: str):
    vis_img = image.copy()
    draw = ImageDraw.Draw(vis_img)
    if detected_faces:
        for fx1, fy1, fx2, fy2 in detected_faces:
            draw.rectangle([fx1, fy1, fx2, fy2], outline=(0, 255, 0), width=2)
    elif not used_fallback:
        draw.rectangle(list(crop_box[:4]), outline=(0, 255, 0), width=2)

    for px, py in pts_orig:
        draw.ellipse([px - 1, py - 1, px + 1, py + 1], fill=(255, 50, 50))
    vis_img.save(save_path)


@torch.inference_mode()
def run_inference_on_image(
    image_path: str,
    model: torch.nn.Module,
    device: torch.device,
    img_size: int = 224,
    padding: float = 0.25,
    bbox_hint=None,
    vis_save_path: str = None,
):
    image = Image.open(image_path).convert("RGB")
    img_w, img_h = image.size

    detected_faces = detect_faces_opencv(np.array(image))
    face_count = len(detected_faces)
    face_present, raw_box, bbox_source, used_fallback = _select_face_box(
        detected_faces, bbox_hint, img_w, img_h
    )
    cx1, cy1, cx2, cy2, crop_w, crop_h = _expand_crop_box(raw_box, img_w, img_h, padding)

    cropped = image.crop((cx1, cy1, cx2, cy2)).resize((img_size, img_size), Image.BILINEAR)
    inp = FACE_TRANSFORM(cropped).unsqueeze(0).to(device)

    pts_norm = model(inp).squeeze(0).cpu().numpy().reshape(-1, 2)
    pts_orig = np.column_stack([
        cx1 + pts_norm[:, 0] * crop_w,
        cy1 + pts_norm[:, 1] * crop_h,
    ])
    num_pts = len(pts_orig)

    head_pose, eye_mouth_metrics = {}, {}
    if num_pts == 68:
        left_ear = compute_ear(pts_orig[36:42])
        right_ear = compute_ear(pts_orig[42:48])
        avg_ear = round((left_ear + right_ear) / 2.0, 4)
        mar = round(compute_mar(pts_orig[60:68]), 4)
        head_pose = estimate_head_pose(pts_orig, reliable_face=not used_fallback)
        eye_mouth_metrics = {
            "left_eye_ear": round(left_ear, 4),
            "right_eye_ear": round(right_ear, 4),
            "avg_ear": avg_ear,
            "mouth_mar": mar,
            "eyes_closed_flag": bool(avg_ear < 0.20),
            "mouth_open_flag": bool(mar > 0.55),
        }

    if vis_save_path is not None:
        _save_visualization(image, detected_faces, (cx1, cy1, cx2, cy2), used_fallback, pts_orig, vis_save_path)

    return {
        "image_name": os.path.basename(image_path),
        "image_size": {"width": img_w, "height": img_h},
        "face_detection": {
            "face_present": bool(face_present),
            "face_count": int(face_count),
            "multiple_faces_flag": bool(face_count > 1),
            "bbox_source": bbox_source,
            "used_full_frame_fallback": bool(used_fallback),
        },
        "primary_face_bbox": {
            "x1": round(float(cx1), 2),
            "y1": round(float(cy1), 2),
            "x2": round(float(cx2), 2),
            "y2": round(float(cy2), 2),
        },
        "num_landmarks": int(num_pts),
        "landmarks_px": [
            {"id": int(i), "x": round(float(pts_orig[i, 0]), 2), "y": round(float(pts_orig[i, 1]), 2)}
            for i in range(num_pts)
        ],
        "head_pose": head_pose,
        "proctoring_metrics": eye_mouth_metrics,
    }
