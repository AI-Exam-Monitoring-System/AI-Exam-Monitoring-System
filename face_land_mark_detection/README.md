# AI-Exam-Monitoring-System
# Facial Landmark Detection (CNN)

Facial landmark localization (68 points) and proctoring metrics (EAR, MAR, and head pose estimation) using a ResNet50 backbone with an optional `SpatialAttentionModule`.

## Best Experiment
- **Experiment:** `exp1_resnet50_lr1e-3_bs32`
- **Validation Loss:** `0.01280`
- **Validation MAE:** `4.62 px`
- **Validation RMSE:** `6.17 px`

## Repository Contents
- `face_detection.ipynb`: End-to-end Google Colab notebook.
- `loss_curve.png`: Validation loss curves across experiments.
- `sample_landmarks.png`: Sample facial landmark visualization.
- `sample_output.json`: Sample inference output with landmarks, head pose, and EAR/MAR metrics.

## Storage Note
Dataset files and model checkpoints (`best_resnet50_landmarks.pth`) are kept on Google Drive rather than GitHub.
