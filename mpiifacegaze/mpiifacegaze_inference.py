"""Self-contained inference module for the MPIIFaceGaze MobileOne-S0 pipeline.

Defines the reparameterized MobileOne-S0 architecture inline so this file can
be copied into another project with no dependency on the rest of this repo.
Matches the architecture, preprocessing, bin decoding, and 3D gaze vector
convention defined in ``mpiifacegaze_pipeline.ipynb``.

Example (Python integration):
    from mpiifacegaze_inference import GazeEstimator

    estimator = GazeEstimator("path/to/mobileone_s1.pt")
    pred = estimator.predict("face.jpg")
    print(pred.to_dict())

    # OpenCV BGR frame + face detector bbox (x1, y1, x2, y2):
    # pred = estimator.predict_crop(frame, (x1, y1, x2, y2), color_order="BGR")

Example (CLI / subprocess integration):
    python mpiifacegaze_inference.py face.jpg --weights path/to/mobileone_s1.pt
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Literal, Sequence, Union

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms

# Matches mpiifacegaze_pipeline.ipynb
DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "mobileone_s1.pt"
INPUT_SIZE = (448, 448)
NUM_BINS = 90
BIN_WIDTH_DEG = 4.0
ANGLE_OFFSET_DEG = 180.0
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ColorOrder = Literal["RGB", "BGR"]
ImageInput = Union[str, Path, Image.Image, np.ndarray]


class _MobileOneBlock(nn.Module):
    """Inference-mode (reparameterized) MobileOne building block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.se = nn.Identity()
        self.activation = nn.ReLU()
        self.reparam_conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.se(self.reparam_conv(x)))


class _MobileOneS0(nn.Module):
    """Standalone MobileOne-S0 gaze model in inference mode (yaw & pitch heads)."""

    def __init__(
        self,
        num_classes: int = NUM_BINS,
        num_blocks_per_stage: tuple[int, int, int, int] = (2, 8, 10, 1),
        width_multipliers: tuple[float, float, float, float] = (0.75, 1.0, 1.0, 2.0),
    ) -> None:
        super().__init__()
        self.in_planes = min(64, int(64 * width_multipliers[0]))
        self.stage0 = _MobileOneBlock(3, self.in_planes, kernel_size=3, stride=2, padding=1)
        self.stage1 = self._make_stage(int(64 * width_multipliers[0]), num_blocks_per_stage[0])
        self.stage2 = self._make_stage(int(128 * width_multipliers[1]), num_blocks_per_stage[1])
        self.stage3 = self._make_stage(int(256 * width_multipliers[2]), num_blocks_per_stage[2])
        self.stage4 = self._make_stage(int(512 * width_multipliers[3]), num_blocks_per_stage[3])
        self.gap = nn.AdaptiveAvgPool2d(output_size=1)
        out_features = int(512 * width_multipliers[3])
        self.fc_yaw = nn.Linear(out_features, num_classes)
        self.fc_pitch = nn.Linear(out_features, num_classes)

    def _make_stage(self, planes: int, num_blocks: int) -> nn.Sequential:
        strides = [2] + [1] * (num_blocks - 1)
        blocks: list[nn.Module] = []
        for stride in strides:
            blocks.append(
                _MobileOneBlock(
                    self.in_planes,
                    self.in_planes,
                    kernel_size=3,
                    stride=stride,
                    padding=1,
                    groups=self.in_planes,
                )
            )
            blocks.append(
                _MobileOneBlock(
                    self.in_planes,
                    planes,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    groups=1,
                )
            )
            self.in_planes = planes
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.stage0(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        return self.fc_yaw(x), self.fc_pitch(x)


@dataclass(frozen=True)
class GazePrediction:
    """Single gaze estimation result using the MobileGaze / notebook convention."""

    yaw_deg: float
    pitch_deg: float
    yaw_rad: float
    pitch_rad: float
    vector: tuple[float, float, float]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        data = asdict(self)
        data["vector"] = list(self.vector)
        return data


def gaze_vector_from_angles(yaw_rad: float, pitch_rad: float) -> tuple[float, float, float]:
    """Convert yaw and pitch (radians) to a unit 3D gaze direction vector."""
    cos_p = math.cos(pitch_rad)
    return (
        -cos_p * math.sin(yaw_rad),
        -math.sin(pitch_rad),
        -cos_p * math.cos(yaw_rad),
    )


def _to_pil_rgb(image: ImageInput, color_order: ColorOrder = "RGB") -> Image.Image:
    """Convert a path, PIL image, or NumPy array into an RGB PIL image."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as img:
            return img.convert("RGB")

    if isinstance(image, Image.Image):
        return image.convert("RGB")

    if isinstance(image, np.ndarray):
        if image.size == 0:
            raise ValueError("Input image array is empty.")
        arr = image
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            return Image.fromarray(arr).convert("RGB")
        if arr.ndim != 3 or arr.shape[2] not in (3, 4):
            raise ValueError(f"Expected image shape (H, W), (H, W, 3), or (H, W, 4); got {arr.shape}.")
        if color_order == "BGR":
            arr = arr[..., 2::-1] if arr.shape[2] == 4 else arr[..., ::-1]
        elif color_order == "RGB":
            arr = arr[..., :3]
        else:
            raise ValueError(f"Unsupported color_order: {color_order!r}. Use 'RGB' or 'BGR'.")
        return Image.fromarray(np.ascontiguousarray(arr), mode="RGB")

    raise TypeError(f"Unsupported image type: {type(image).__name__}")


class GazeEstimator:
    """Reusable gaze estimator wrapping the notebook's MobileOne-S0 model.

    Note: The notebook saves its best MobileOne-S0 state dict to
    ``output/mpiifacegaze/mobileone_s1.pt``, so this class defaults to that
    path while instantiating ``mobileone_s0(..., num_classes=90, inference_mode=True)``.
    """

    def __init__(
        self,
        weights_path: str | Path = DEFAULT_WEIGHTS,
        device: str | torch.device | None = None,
    ) -> None:
        self.weights_path = Path(weights_path).expanduser().resolve()
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"Model weights not found: {self.weights_path}")

        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.transform = transforms.Compose(
            [
                transforms.Resize(INPUT_SIZE),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
        self._bin_indices = torch.arange(NUM_BINS, device=self.device, dtype=torch.float32)

        model = _MobileOneS0(num_classes=NUM_BINS)
        state_dict = torch.load(self.weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=True)
        self.model = model.to(self.device).eval()

    def _decode(self, yaw_logits: torch.Tensor, pitch_logits: torch.Tensor) -> list[GazePrediction]:
        yaw_deg = (yaw_logits.softmax(dim=1) * self._bin_indices).sum(dim=1) * BIN_WIDTH_DEG - ANGLE_OFFSET_DEG
        pitch_deg = (pitch_logits.softmax(dim=1) * self._bin_indices).sum(dim=1) * BIN_WIDTH_DEG - ANGLE_OFFSET_DEG

        results: list[GazePrediction] = []
        for y_deg, p_deg in zip(yaw_deg.cpu().tolist(), pitch_deg.cpu().tolist()):
            y_rad = math.radians(y_deg)
            p_rad = math.radians(p_deg)
            results.append(
                GazePrediction(
                    yaw_deg=y_deg,
                    pitch_deg=p_deg,
                    yaw_rad=y_rad,
                    pitch_rad=p_rad,
                    vector=gaze_vector_from_angles(y_rad, p_rad),
                )
            )
        return results

    def predict(self, image: ImageInput, color_order: ColorOrder = "RGB") -> GazePrediction:
        """Predict gaze direction from a single image."""
        return self.predict_batch([image], color_order=color_order)[0]

    def predict_batch(
        self,
        images: Sequence[ImageInput],
        color_order: ColorOrder = "RGB",
    ) -> list[GazePrediction]:
        """Predict gaze directions for a batch of images."""
        if not images:
            return []

        batch = torch.stack(
            [self.transform(_to_pil_rgb(img, color_order=color_order)) for img in images],
            dim=0,
        ).to(self.device, non_blocking=self.device.type == "cuda")

        with torch.inference_mode():
            yaw_logits, pitch_logits = self.model(batch)
            return self._decode(yaw_logits, pitch_logits)

    def predict_crop(
        self,
        frame: np.ndarray,
        bbox: Sequence[float],
        color_order: ColorOrder = "BGR",
        pad_ratio: float = 0.0,
    ) -> GazePrediction:
        """Crop a face region ``(x1, y1, x2, y2)`` from a frame and predict gaze."""
        if len(bbox) < 4:
            raise ValueError(f"Expected bbox with at least 4 values (x1, y1, x2, y2); got {bbox!r}.")
        if frame.ndim < 2 or frame.size == 0:
            raise ValueError(f"Invalid frame shape: {frame.shape}")

        height, width = frame.shape[:2]
        x1, y1, x2, y2 = (float(v) for v in bbox[:4])
        if pad_ratio > 0.0:
            dx = (x2 - x1) * pad_ratio
            dy = (y2 - y1) * pad_ratio
            x1, y1, x2, y2 = x1 - dx, y1 - dy, x2 + dx, y2 + dy

        ix1 = max(0, min(width, int(math.floor(x1))))
        iy1 = max(0, min(height, int(math.floor(y1))))
        ix2 = max(0, min(width, int(math.ceil(x2))))
        iy2 = max(0, min(height, int(math.ceil(y2))))
        if ix2 <= ix1 or iy2 <= iy1:
            raise ValueError(f"Bounding box {bbox[:4]} produces an empty crop for frame size {(width, height)}.")

        crop = frame[iy1:iy2, ix1:ix2]
        return self.predict(crop, color_order=color_order)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MPIIFaceGaze MobileOne-S0 inference and output JSON.")
    parser.add_argument("images", nargs="+", help="One or more input image paths.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Path to model .pt state dict.")
    parser.add_argument("--device", type=str, default=None, help="Torch device (e.g. 'cuda', 'cpu').")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    estimator = GazeEstimator(weights_path=args.weights, device=args.device)
    predictions = estimator.predict_batch(args.images)
    payload = [
        {"image": str(path), **pred.to_dict()}
        for path, pred in zip(args.images, predictions)
    ]
    print(json.dumps(payload if len(payload) > 1 else payload[0], indent=2))


if __name__ == "__main__":
    main()
