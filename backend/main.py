"""FastAPI application for live inference and examiner event review."""
import base64
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .pipeline import MonitoringPipeline, decode_image
from .rules import RULES, RuleTracker

app = FastAPI(title="Exam Monitor")
pipeline = None
model_lock = threading.Lock()
events_lock = threading.Lock()
events = []
trackers = {}
started = time.monotonic()


class DemoEvent(BaseModel):
    type: str
    studentId: str = Field(min_length=1, max_length=64)


class Review(BaseModel):
    status: Literal["confirmed", "dismissed"]


def create_event(name, student_id, source, snapshot=None):
    severity, description, _ = RULES[name]
    event = {
        "id": str(uuid.uuid4()),
        "type": name,
        "severity": severity,
        "description": description,
        "studentId": student_id,
        "time": datetime.now(timezone.utc).isoformat(),
        "status": "pending",
        "source": source,
        "snapshot": snapshot,
    }
    with events_lock:
        events.insert(0, event)
        del events[200:]
    return event


@app.get("/api/health")
def health():
    return {"status": "online", "models_loaded": pipeline is not None}


@app.post("/api/frame")
def frame(student_id: str = Form(..., min_length=1, max_length=64), image: UploadFile = File(...)):
    global pipeline
    data = image.file.read(2_000_001)
    if len(data) > 2_000_000:
        raise HTTPException(413, "Frame is too large")
    decoded = decode_image(data)
    if decoded is None:
        raise HTTPException(400, "Invalid image")
    with model_lock:
        if pipeline is None:
            pipeline = MonitoringPipeline()
        result = pipeline.predict(decoded)
        now = time.monotonic()
        tracker = trackers.setdefault(student_id, RuleTracker())
        alerts = tracker.update(result, now)
        if alerts:
            snapshot = "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
            for name in alerts:
                create_event(name, student_id, "live", snapshot)
    result["student_id"] = student_id
    result["time"] = now - started
    result["alerts"] = alerts
    return result


@app.get("/api/events")
def list_events():
    with events_lock:
        return list(events)


@app.post("/api/events/simulate")
def simulate_event(payload: DemoEvent):
    if payload.type not in RULES:
        raise HTTPException(400, "Unknown event type")
    return create_event(payload.type, payload.studentId, "demo")


@app.post("/api/events/{event_id}/review")
def review_event(event_id: str, payload: Review):
    with events_lock:
        for event in events:
            if event["id"] == event_id:
                event["status"] = payload.status
                return dict(event)
    raise HTTPException(404, "Event not found")


@app.on_event("shutdown")
def shutdown():
    if pipeline is not None:
        pipeline.close()


dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
