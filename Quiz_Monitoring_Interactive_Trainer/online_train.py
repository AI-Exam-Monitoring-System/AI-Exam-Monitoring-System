import argparse
import json
import random
import subprocess
import sys
import uuid
from collections import Counter
from pathlib import Path

NAMES = ["book", "extra_person", "laptop", "phone", "student"]


def split_data(root):
    images = sorted((root / "images/train").rglob("*.jpg"))
    val = sorted((root / "images/val").rglob("*.jpg"))

    if val:
        return images, val

    fixed = root / "online_holdout.txt"

    if fixed.exists():
        val = [
            Path(p)
            for p in fixed.read_text().splitlines()
            if p
        ]

        if not all(p in images for p in val):
            raise ValueError("A fixed holdout image is missing.")

    else:
        def labels(p):
            lab = (
                root / "labels/train" /
                p.relative_to(root / "images/train").with_suffix(".txt")
            )

            return {
                int(line.split()[0])
                for line in lab.read_text().splitlines()
                if line.strip()
            }

        classes = {p: labels(p) for p in images}

        counts = Counter(
            c for cs in classes.values() for c in cs
        )

        pool = images.copy()
        random.Random(42).shuffle(pool)

        seen = set()
        val = []

        for _ in range(max(1, len(images) // 5)):

            eligible = [
                p for p in pool
                if all(counts[c] > 1 for c in classes[p])
            ]

            if not eligible:
                break

            p = max(
                eligible,
                key=lambda p: len(classes[p] - seen)
            )

            val.append(p)
            pool.remove(p)
            seen.update(classes[p])
            counts.subtract(classes[p])

        if not val or not seen:
            raise ValueError("Collect more positive samples.")

        fixed.write_text(
            "\n".join(p.as_posix() for p in val)
        )

    return [p for p in images if p not in set(val)], val


def fit(job, weights, gpu, epochs):
    import gc
    import torch
    from ultralytics import YOLO

    job = Path(job)

    options = dict(
        data=str(job / "data.yaml"),
        imgsz=480,
        batch=1,
        device=gpu,
        workers=0
    )

    def score(path):
        m = YOLO(str(path))

        s = float(
            m.val(
                **options,
                plots=False,
                verbose=False
            ).box.map
        )

        del m
        gc.collect()
        torch.cuda.empty_cache()

        return s

    before = score(weights)

    model = YOLO(weights)

    model.train(
        **options,
        epochs=int(epochs),
        optimizer="AdamW",
        lr0=0.0001,
        mosaic=0.0,
        patience=int(epochs),
        project=str(job / "fit"),
        name="round",
        plots=False
    )

    candidate = (
        Path(model.trainer.save_dir) / "weights/best.pt"
    )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    after = score(candidate)

    (job / "result.json").write_text(json.dumps({
        "weights": str(candidate.resolve()),
        "before": before,
        "after": after
    }))


def live():
    import trainer

    p = argparse.ArgumentParser()

    p.add_argument("--every", type=int, default=15)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--session", default="train_room1")
    p.add_argument("--dataset", default="dataset")
    p.add_argument("--weights")
    p.add_argument("--camera", type=int, default=0)

    a = p.parse_args()

    if a.every < 1 or a.epochs < 1:
        p.error("--every and --epochs must be positive")

    root = Path(a.dataset).resolve()
    root.mkdir(parents=True, exist_ok=True)

    latest = root / "online_latest.txt"

    current = Path(
        a.weights or (
            latest.read_text().strip()
            if latest.exists()
            else "best.pt"
        )
    ).resolve()

    if not current.is_file():
        p.error(f"Missing weights: {current}")

    a.weights = str(current)
    a.device = "cpu"
    a.split = "train"
    a.imgsz = 480
    a.conf = 0.25
    a.manual = False
    a.fp32 = True

    seen_file = root / "online_seen.txt"

    total = len(
        list((root / "images/train").rglob("*.jpg"))
    )

    pending = (
        max(0, total - int(seen_file.read_text()))
        if seen_file.exists()
        else total
    )

    process = job = None

    old_save = trainer.save_sample
    old_predict = trainer.CameraPredictor.predict

    def launch():
        nonlocal process, job, pending

        if process is not None or pending < a.every:
            return

        try:
            train, val = split_data(root)

            if not train or not val:
                raise ValueError("Need train and validation data.")

            job = Path(
                "runs/online", uuid.uuid4().hex[:8]
            ).resolve()

            job.mkdir(parents=True)

            for name, files in [
                ("train", train),
                ("val", val)
            ]:
                (job / f"{name}.txt").write_text(
                    "\n".join(p.as_posix() for p in files)
                )

            cfg = {
                "path": root.as_posix(),
                "train": (job / "train.txt").as_posix(),
                "val": (job / "val.txt").as_posix(),
                "names": NAMES
            }

            (job / "data.yaml").write_text(json.dumps(cfg))

            process = subprocess.Popen([
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--worker",
                str(job),
                str(current),
                "0",
                str(a.epochs)
            ])

            seen_file.write_text(
                str(len(list(
                    (root / "images/train").rglob("*.jpg")
                )))
            )

            print(
                f"ONLINE TRAINING STARTED: "
                f"{len(train)} train, {len(val)} val",
                flush=True
            )

        except Exception as exc:
            print(f"Training not started: {exc}", flush=True)

        finally:
            pending = 0

    def finish(predictor=None, wait=False):
        nonlocal process, current

        if process is None:
            return

        if not wait and process.poll() is None:
            return

        rc = process.wait()
        process = None

        if rc != 0 or not (job / "result.json").exists():
            print("Training failed. Previous model kept.")
            return

        r = json.loads(
            (job / "result.json").read_text()
        )

        print(
            f"mAP50-95: "
            f"{r['before']:.3f} -> {r['after']:.3f}"
        )

        if (
            r["after"] >= r["before"]
            and Path(r["weights"]).is_file()
        ):
            current = Path(r["weights"])

            latest.write_text(str(current))

            if predictor is not None:
                predictor._release()
                predictor.a.weights = str(current)
                predictor.device = "cpu"
                predictor.reason = ""

            print(f"UPDATED MODEL: {current}", flush=True)

        else:
            print("Candidate rejected. Previous model kept.")

    def save(*args, **kwargs):
        nonlocal pending

        result = old_save(*args, **kwargs)
        pending += 1

        return result

    def predict(self, frame):
        finish(self)
        launch()

        return old_predict(self, frame)

    trainer.save_sample = save
    trainer.CameraPredictor.predict = predict

    try:
        trainer.annotate(a)

    finally:
        if process is not None:
            print("Camera closed. Waiting for training.")
            finish(wait=True)


if __name__ == "__main__":

    if sys.argv[1:2] == ["--worker"]:
        fit(*sys.argv[2:])
    else:
        live()