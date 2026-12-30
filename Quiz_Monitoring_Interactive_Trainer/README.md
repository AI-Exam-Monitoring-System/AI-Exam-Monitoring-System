# Interactive Quiz Monitoring Trainer

Designed for Omar's uploaded `best.pt`. Static checkpoint inspection: Ultralytics
8.4.234, YOLO26s detection, 640 input, five classes in this exact order:
0 book, 1 extra_person, 2 laptop, 3 phone, 4 student.

## Windows setup (existing DL_Torch environment)

Put your original `best.pt` next to trainer.py. Keep a separate backup.
Only load trusted .pt checkpoints; these can contain executable pickle data.

```powershell
conda activate DL_Torch
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

If CUDA is not available, install the PyTorch CUDA build matching your system
from https://pytorch.org/get-started/locally/ instead of blindly replacing an
existing working install. Auto device uses GPU 0 if CUDA is detected, else CPU.
If the exact Ultralytics version cannot be installed, use a compatible newer
release that supports YOLO26; do not switch to an older YOLO-only version.

## Collect

```powershell
python trainer.py annotate --split train --session train_room1
```

- Live mode supports both end-to-end checkpoints and standard detection
  checkpoints that require NMS. Default weights, dataset and output paths are
  relative to trainer.py, so launching from the project root also works.
- SPACE freezes the displayed frame and its exact predictions for review.
- Click a box to select it. Press 1–5 to correct its class.
- D deletes the selected erroneous box; X clears all boxes.
- N starts a new box. Choose class 1–5 and drag its bounding box.
- S saves the reviewed original frame and YOLO labels (not the drawn preview).
- SPACE resumes. Q or Esc quits. No frame is saved automatically.
- Camera 1: add `--camera 1`. To force GPU, add `--device 0`.

Example: model predicts phone over a sharpener. Freeze; click that box; D.
Keep or add ALL other visible target objects (including the student), then S.
A completely empty label file is valid only if no target object appears.
A missed phone should be manually boxed with N, 4, drag, S.
Keep student versus extra_person annotation rules consistent; this is a
context-dependent distinction and can still be unreliable with the camera alone.

Use varied objects, lighting, pose, distance, people and normal activity.
Have participants consent. Collect local footage only; the script does not upload it.
Do not collect nearly identical frames repeatedly.

## Validation and test

Create entirely separate recordings/people for validation and test. Never use
near-identical frames or the same recording in different splits. The session
registry rejects reuse of a session name across splits but cannot detect renamed
duplicates or the same person.

```powershell
python trainer.py annotate --split val --session val_room2
python trainer.py annotate --split test --session test_room3
```

Aim for hundreds of varied training frames and enough separate val/test examples
per class, including hard negatives. The script requires all five classes in
train and val; preserving them matters since original data is unavailable.

## Update weights

```powershell
python trainer.py train --device 0 --epochs 30 --batch 4
```

Use --device cpu if necessary. This is a fresh fine-tuning run starting from
your existing weights, not resuming the original Kaggle optimizer. It writes
candidate weights under runs/interactive/<run>/weights/best.pt and a
comparison.json report; original weights are NOT modified. Baseline and
candidate metrics use test if supplied, otherwise validation. Test should
remain held out and not be repeatedly used to select hyperparameters; use a
fresh test after iterative tuning. Inspect per-class errors and normal-session
false alerts before deploying a candidate. If acceptable, run annotate again
with --weights <candidate> or use the new weights in your project.

The app uses only the given five classes. It does not invent an anomaly class
or automatically accuse a student of cheating. A sharpener is background, not
a sixth class. New classes require a separately designed training dataset.

This tool was syntax-checked and label formatting tested, but camera, CUDA,
Ultralytics runtime and actual training were not available for live testing
in the build environment. Your project's separate preprocessing code was
not supplied; this standalone module uses standard Ultralytics preprocessing.
