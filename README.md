# AI Exam Monitoring System

A React and FastAPI classroom demo that processes webcam frames with YOLO, MediaPipe, MobileOne and a facial landmark CNN. It logs model-triggered events for examiner review.

## Setup

Use Python 3.12 and Node.js 20 or later.

From the repository root, install the Python and React dependencies:

```powershell
python -m pip install -r backend/requirements.txt
npm install --prefix frontend
npm run build --prefix frontend
```

Place the model checkpoints in the following folders:

- object_detection/best.pt
- face_land_mark_detection/best_resnet50_landmarks.pth
- eye_gaze_detection/mobileone_s0.pt
- hand_detection/hand_landmarker.task

The gaze detector loads its RetinaFace checkpoint on first use. Have network access available for that one-time download or provide the cached checkpoint in .uniface.

## Full-stack demo

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8010
```

Open http://127.0.0.1:8010/ in your browser. Start the camera on the examinee page and open the examiner view to review events. Use the demo controls to test sample events without a camera.

For frontend development, run npm run dev --prefix frontend while the backend is running. Vite proxies API calls to port 8010.

Model outputs, reviewer decisions and event snapshots are stored in server memory and reset when the server restarts. The demo is designed for local testing and observations need human review.

## Standalone dashboard

Run python run_demo.py to open the original desktop dashboard. Press Q or Esc to close it.
