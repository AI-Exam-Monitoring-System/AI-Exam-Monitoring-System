import os
import csv
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
import matplotlib.pyplot as plt

from dataset import KeypointsCSVDataset
from model import FacialLandmarkCNN


def compute_pixel_metrics(preds_norm, targets_norm, img_size=224):
    diff_px = (preds_norm - targets_norm) * img_size
    pts_diff = diff_px.view(diff_px.size(0), -1, 2)
    dist_px = torch.sqrt((pts_diff ** 2).sum(dim=-1) + 1e-8)
    mae_px = dist_px.mean().item()
    rmse_px = torch.sqrt((dist_px ** 2).mean()).item()
    return mae_px, rmse_px


def run_experiments(
    csv_path="/content/drive/MyDrive/exam_proctoring_data/cnn_dataset/training_frames_keypoints.csv",
    img_dir="/content/drive/MyDrive/exam_proctoring_data/cnn_dataset/training",
    base_dir="/content/exam_proctoring",
    epochs=8,
    val_split=0.2,
    seed=42,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model_dir = os.path.join(base_dir, "models")
    out_dir = os.path.join(base_dir, "outputs")
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    full_ds = KeypointsCSVDataset(csv_path, img_dir, img_size=224, padding=0.25, transform=transform)
    val_len = int(len(full_ds) * val_split)
    train_len = len(full_ds) - val_len
    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(full_ds, [train_len, val_len], generator=generator)

    experiments = [
        {"name": "exp1_resnet50_lr1e-3_bs32", "lr": 1e-3, "bs": 32, "wd": 1e-4, "sam": False},
        {"name": "exp2_resnet50_lr5e-4_bs32", "lr": 5e-4, "bs": 32, "wd": 3e-4, "sam": False},
        {"name": "exp3_resnet50_sam_lr5e-4_bs32", "lr": 5e-4, "bs": 32, "wd": 3e-4, "sam": True},
    ]

    criterion = nn.SmoothL1Loss(beta=0.02)
    best_val_loss = float("inf")
    best_ckpt_path = os.path.join(model_dir, "best_resnet50_landmarks.pth")
    results_rows = []
    curves = {}

    for exp in experiments:
        print(f"\n--- Running {exp['name']} (lr={exp['lr']}, bs={exp['bs']}, wd={exp['wd']}, SAM={exp['sam']}) ---")
        train_loader = DataLoader(train_ds, batch_size=exp["bs"], shuffle=True, num_workers=2)
        val_loader = DataLoader(val_ds, batch_size=exp["bs"], shuffle=False, num_workers=2)

        model = FacialLandmarkCNN(
            num_outputs=136,
            backbone_name="resnet50",
            pretrained=True,
            dropout_rate=0.3,
            use_spatial_attention=exp["sam"],
        ).to(device)
        model.freeze_backbone(unfreeze_layer4=True)

        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=exp["lr"],
            weight_decay=exp["wd"],
        )

        train_losses, val_losses = [], []
        best_exp_val_loss = float("inf")
        best_exp_mae, best_exp_rmse = 0.0, 0.0

        for epoch in range(1, epochs + 1):
            model.train()
            tr_loss = 0.0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                preds = model(x)
                loss = criterion(preds, y)
                loss.backward()
                optimizer.step()
                tr_loss += loss.item() * x.size(0)
            tr_loss /= len(train_ds)

            model.eval()
            va_loss, mae_sum, rmse_sum = 0.0, 0.0, 0.0
            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(device), y.to(device)
                    preds = model(x)
                    loss = criterion(preds, y)
                    va_loss += loss.item() * x.size(0)
                    mae_px, rmse_px = compute_pixel_metrics(preds, y, img_size=224)
                    mae_sum += mae_px * x.size(0)
                    rmse_sum += rmse_px * x.size(0)

            va_loss /= len(val_ds)
            val_mae = mae_sum / len(val_ds)
            val_rmse = rmse_sum / len(val_ds)

            train_losses.append(tr_loss)
            val_losses.append(va_loss)
            print(
                f"Epoch [{epoch}/{epochs}] | Train Loss: {tr_loss:.5f} | "
                f"Val Loss: {va_loss:.5f} | Val MAE: {val_mae:.2f}px | Val RMSE: {val_rmse:.2f}px"
            )

            if va_loss < best_exp_val_loss:
                best_exp_val_loss = va_loss
                best_exp_mae = val_mae
                best_exp_rmse = val_rmse

            if va_loss < best_val_loss:
                best_val_loss = va_loss
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "num_outputs": 136,
                        "backbone_name": "resnet50",
                        "use_spatial_attention": exp["sam"],
                        "experiment": exp["name"],
                        "val_loss": va_loss,
                        "val_mae_px": val_mae,
                    },
                    best_ckpt_path,
                )

        curves[exp["name"]] = (train_losses, val_losses)
        results_rows.append({
            "experiment": exp["name"],
            "backbone": "resnet50",
            "spatial_attention": exp["sam"],
            "learning_rate": exp["lr"],
            "batch_size": exp["bs"],
            "weight_decay": exp["wd"],
            "best_val_loss": round(best_exp_val_loss, 5),
            "best_val_mae_px": round(best_exp_mae, 2),
            "best_val_rmse_px": round(best_exp_rmse, 2),
        })

    csv_out = os.path.join(out_dir, "tuning_results.csv")
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results_rows[0].keys()))
        writer.writeheader()
        writer.writerows(results_rows)

    plt.figure(figsize=(8, 5))
    for name, (_, va_losses) in curves.items():
        plt.plot(range(1, epochs + 1), va_losses, marker="o", label=name)
    plt.title("Validation Loss Across Experiments")
    plt.xlabel("Epoch")
    plt.ylabel("Val Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    curve_out = os.path.join(out_dir, "loss_curve.png")
    plt.tight_layout()
    plt.savefig(curve_out, dpi=150)
    plt.close()

    print("\n=== Tuning Completed ===")
    print(f"Best Val Loss: {best_val_loss:.4f}")
    print(f"Saved best model to: {best_ckpt_path}")
    print(f"Saved tuning table to: {csv_out}")
    print(f"Saved loss chart to: {curve_out}")
