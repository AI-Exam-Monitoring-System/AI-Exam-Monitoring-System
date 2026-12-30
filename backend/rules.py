"""Per-student duration rules and event descriptions."""
from collections import deque

RULES = {
    "Phone detected": ("high", "A phone was visible for 2 seconds.", 2),
    "Second person": ("high", "A second person was visible for 2 seconds.", 2),
    "No face detected": ("medium", "No face was visible for 5 seconds.", 5),
    "Looking away": ("low", "Head or gaze direction changed for 4 seconds.", 4),
    "Repeated looking down": ("medium", "Three downward looks occurred within 1 minute.", 0),
}


class RuleTracker:
    def __init__(self):
        self.started = {}
        self.fired = set()
        self.down_times = deque()
        self.was_down = False
        self.last_frame = None

    def update(self, frame, now):
        if self.last_frame is not None and now - self.last_frame > 3:
            self.started.clear()
            self.fired.clear()
            self.was_down = False
        self.last_frame = now
        labels = [obj["class_name"] for obj in frame["objects"]]
        head = frame.get("head") or {}
        gaze = frame.get("gaze") or {}
        gaze_away = bool(gaze and (abs(gaze["gaze_yaw"]) > 25 or abs(gaze["gaze_pitch"]) > 25))
        head_away = head.get("pose_reliable", False) and (
            head.get("horizontal_direction") in ("left", "right")
            or head.get("vertical_direction") in ("up", "down")
        )
        down = head.get("pose_reliable", False) and head.get("vertical_direction") == "down"
        conditions = {
            "Phone detected": "phone" in labels,
            "Second person": "extra_person" in labels or len(frame["faces"]) > 1 or labels.count("student") > 1,
            "No face detected": len(frame["faces"]) == 0,
            "Looking away": bool(head_away or gaze_away),
        }
        alerts = []
        for name, active in conditions.items():
            if not active:
                self.started.pop(name, None)
                self.fired.discard(name)
                continue
            start = self.started.setdefault(name, now)
            if now - start >= RULES[name][2] and name not in self.fired:
                self.fired.add(name)
                alerts.append(name)
        while self.down_times and now - self.down_times[0] > 60:
            self.down_times.popleft()
        if down and not self.was_down:
            self.down_times.append(now)
            if len(self.down_times) >= 3:
                alerts.append("Repeated looking down")
                self.down_times.clear()
        self.was_down = down
        return alerts
