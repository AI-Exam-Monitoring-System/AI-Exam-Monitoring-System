# MPIIFaceGaze — MobileOne-S0 Gaze Estimation

Self-contained fine-tuned gaze estimation package (notebook, weights, and standalone inference module) built for integration into the AI Exam Monitoring System without touching the existing `eye_gaze_detection/` module.

## Contents

- `mpiifacegaze_pipeline.ipynb`: Fine-tuning and evaluation notebook on MPIIFaceGaze.
- `mobileone_s1.pt`: Saved best checkpoint (4,988,725 bytes, epoch 5). **Note:** despite the filename, this is a **MobileOne-S0** state dict in reparameterized inference mode (`num_classes=90`).
- `mpiifacegaze_inference.py`: Completely standalone inference module. It inlines the inference-mode MobileOne-S0 architecture (`_MobileOneBlock`, `_MobileOneS0`) so it has zero imports from other repository files and no `opencv-python` or `uniface` dependency.

## Requirements

```powershell
python -m pip install torch torchvision numpy Pillow
```

## Model & Training Summary

From `mpiifacegaze_pipeline.ipynb`:

- **Backbone:** `mobileone_s0` (`inference_mode=True`, 90 yaw bins and 90 pitch bins, 4° per bin over `[-180°, 180°]`)
- **Dataset:** MPIIFaceGaze — 36,167 training images, 1,500 validation images (held-out participant `p14`)
- **Preprocessing:** RGB → `Resize((448, 448))` → `ToTensor()` → ImageNet normalize (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`)
- **Optimization:** `AdamW(lr=1e-5)`, `batch_size=64`, configured for 10 epochs (recorded run reached epoch 6 at 26%; checkpoint saved from epoch 5)
- **Loss:** Cross-entropy on yaw/pitch bin indices + MSE on expected yaw/pitch angles (degrees)
- **3D gaze vector:** `(-cos(pitch) * sin(yaw), -sin(pitch), -cos(pitch) * cos(yaw))` (radians)

| Epoch | Train Loss | Validation Loss (`p14`) | Checkpoint |
| --- | ---: | ---: | --- |
| 1 | 156.6513 | 205.7080 | saved |
| 2 | 128.6613 | 257.7768 | — |
| 3 | 107.3066 | 186.9035 | saved |
| 4 | 92.3793 | 179.7402 | saved |
| 5 | 80.5241 | **155.7381** | **saved (`mobileone_s1.pt`)** |

## Usage

### Python API

`GazeEstimator()` automatically loads the sibling `mobileone_s1.pt` checkpoint and selects CUDA if available (otherwise CPU).

```python
from mpiifacegaze.mpiifacegaze_inference import GazeEstimator

estimator = GazeEstimator()  # or GazeEstimator("path/to/mobileone_s1.pt", device="cpu")

# 1. Single face image (file path, PIL.Image, or NumPy array)
pred = estimator.predict("face.jpg")
print(pred.to_dict())

# 2. Batch inference
preds = estimator.predict_batch(["face1.jpg", "face2.jpg"])

# 3. OpenCV BGR frame + external face detector bbox (x1, y1, x2, y2)
pred = estimator.predict_crop(frame, (x1, y1, x2, y2), color_order="BGR", pad_ratio=0.0)
```

### CLI (JSON Output)

Outputs JSON to `stdout` for subprocess integration:

```powershell
python mpiifacegaze/mpiifacegaze_inference.py face.jpg --weights mpiifacegaze/mobileone_s1.pt
```

Output format (single image returns an object; multiple images return a list):

```json
{
  "image": "face.jpg",
  "yaw_deg": -2.45,
  "pitch_deg": -20.56,
  "yaw_rad": -0.0427,
  "pitch_rad": -0.3588,
  "vector": [0.0400, 0.3511, -0.9355]
}
```

## Integration Notes

This folder is separate from the repository's existing `eye_gaze_detection/` module:

- `eye_gaze_detection/inference.py` (`GazeDetector`) bundles `RetinaFace`, uses OpenCV and `transforms.Resize(448)` (aspect-ratio preserving), loads `eye_gaze_detection/mobileone_s0.pt`, and returns `{"gaze_yaw", "gaze_pitch", "gaze_vector", "gaze_origin", "face_bbox"}`.
- `mpiifacegaze/mpiifacegaze_inference.py` (`GazeEstimator`) does not bundle a face detector, uses `transforms.Resize((448, 448))` (exact match to training), loads `mpiifacegaze/mobileone_s1.pt`, and returns a `GazePrediction` dataclass (`yaw_deg`, `pitch_deg`, `yaw_rad`, `pitch_rad`, `vector`).

To adapt a `GazePrediction` to the dict shape expected by `interactions/eye_face_object.py`:

```python
x1, y1, x2, y2 = map(int, bbox[:4])
pred = estimator.predict_crop(frame, (x1, y1, x2, y2), color_order="BGR")
gaze = {
    "gaze_yaw": pred.yaw_deg,
    "gaze_pitch": pred.pitch_deg,
    "gaze_vector": list(pred.vector),
    "gaze_origin": [(x1 + x2) / 2, (y1 + y2) / 2],
    "face_bbox": [x1, y1, x2, y2],
}
```

## Re-running the Notebook

`mpiifacegaze_pipeline.ipynb` is provided for training reproducibility. It expects:

- the MPIIFaceGaze dataset under `data/MPIIFaceGaze/Data/Data` (with `p00.txt`–`p14.txt`),
- the base checkpoint at `weights/mobileone_s0.pt`, and
- `models.mobileone.mobileone_s0` importable on `sys.path` (e.g., from the upstream `gaze-estimation` project).
