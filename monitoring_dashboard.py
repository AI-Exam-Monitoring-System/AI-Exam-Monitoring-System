"""Desktop dashboard for live monitoring; independent of model initialization."""
import time
import tkinter as tk

import cv2
from PIL import Image, ImageTk


BG = "#0b1120"
PANEL = "#121d30"
CARD = "#19263c"
TEXT = "#edf3ff"
MUTED = "#91a2bd"
ACCENT = "#49dbc5"

SECTIONS = {
    "Overview": [],
    "Face & head": [
        ("Landmarks available", "face_landmarks_available"),
        ("Eyes closed", "eyes_closed"),
        ("Head direction", "head_direction"),
        ("Head supports target", "head_supports_gaze_target"),
    ],
    "Hand activity": [
        ("Hand interaction", "hand_obj_interaction"),
        ("Phone", "phone_interaction"),
        ("Book", "book_interaction"),
        ("Laptop", "laptop_interaction"),
    ],
    "Eye & gaze": [
        ("Yaw", "gaze_yaw"), ("Pitch", "gaze_pitch"),
        ("Gaze interaction", "eye_obj_interaction"),
        ("Phone", "eye_phone_interaction"),
        ("Book", "eye_book_interaction"),
        ("Laptop", "eye_laptop_interaction"),
    ],
}


class MonitoringDashboard:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Exam Monitor | Live dashboard")
        self.root.geometry("1380x880")
        self.root.minsize(960, 680)
        self.root.configure(bg=BG)
        self.closed = False
        self.started = time.monotonic()
        self.last_frame = self.started
        self.fps = None
        self.features = {}
        self.selected = "Overview"
        self.rows = {}
        self.buttons = {}
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<Escape>", lambda event: self.close())
        self.root.bind("<Key-q>", lambda event: self.close())
        self.root.grid_columnconfigure(1, weight=1)
        self.root.grid_rowconfigure(0, weight=1)

        sidebar = tk.Frame(self.root, bg=PANEL, width=300)
        sidebar.grid(row=0, column=0, sticky="ns")
        sidebar.grid_propagate(False)
        sidebar.grid_columnconfigure(0, weight=1)
        sidebar.grid_rowconfigure(4, weight=1)
        self.label(sidebar, "EXAM / MONITOR", 19, ACCENT, bold=True).grid(
            row=0, column=0, sticky="w", padx=22, pady=(28, 5))
        self.label(sidebar, "Observation workspace", 10, MUTED).grid(
            row=1, column=0, sticky="w", padx=22, pady=(0, 28))
        nav = tk.Frame(sidebar, bg=PANEL)
        nav.grid(row=2, column=0, sticky="ew", padx=16)
        for name in SECTIONS:
            button = tk.Button(
                nav, text=name, anchor="w", font=("Segoe UI", 11, "bold"),
                relief="flat", bd=0, padx=16, pady=11, cursor="hand2",
                activebackground="#243c52", activeforeground=TEXT,
                command=lambda section=name: self.select(section))
            button.pack(fill="x", pady=3)
            self.buttons[name] = button
        self.label(sidebar, "LIVE RESULTS", 10, MUTED, bold=True).grid(
            row=3, column=0, sticky="w", padx=22, pady=(24, 12))
        result_area = tk.Frame(sidebar, bg=PANEL)
        result_area.grid(row=4, column=0, sticky="nsew", padx=(16, 6))
        self.result_canvas = tk.Canvas(result_area, bg=PANEL, highlightthickness=0, width=264)
        scrollbar = tk.Scrollbar(result_area, orient="vertical", command=self.result_canvas.yview)
        self.result_canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.result_canvas.pack(side="left", fill="both", expand=True)
        self.results = tk.Frame(self.result_canvas, bg=PANEL)
        result_window = self.result_canvas.create_window((0, 0), window=self.results, anchor="nw")
        self.results.bind("<Configure>", lambda event: self.result_canvas.configure(
            scrollregion=self.result_canvas.bbox("all")))
        self.result_canvas.bind("<Configure>", lambda event: self.result_canvas.itemconfigure(
            result_window, width=event.width))
        self.result_canvas.bind("<Enter>", lambda event: self.result_canvas.bind_all("<MouseWheel>", self.scroll))
        self.result_canvas.bind("<Leave>", lambda event: self.result_canvas.unbind_all("<MouseWheel>"))
        self.label(sidebar, "Observations are model estimates", 9, MUTED).grid(
            row=5, column=0, sticky="w", padx=22, pady=18)

        body = tk.Frame(self.root, bg=BG)
        body.grid(row=0, column=1, sticky="nsew", padx=28, pady=24)
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(3, weight=1)
        header = tk.Frame(body, bg=BG)
        header.grid(row=0, column=0, sticky="ew")
        self.label(header, "Live monitoring", 26, TEXT, bold=True, bg=BG).pack(side="left")
        self.label(header, "●  LIVE SESSION", 10, ACCENT, bold=True, bg=BG).pack(side="right")
        self.label(body, "Camera feed and real-time observation results", 11, MUTED, bg=BG).grid(
            row=1, column=0, sticky="w", pady=(6, 24))
        metrics = tk.Frame(body, bg=BG)
        metrics.grid(row=2, column=0, sticky="ew", pady=(0, 20))
        self.metrics = {}
        for index, title in enumerate(("HANDS DETECTED", "FACE LANDMARKS", "GAZE TRACKING")):
            metrics.grid_columnconfigure(index, weight=1, uniform="metric")
            card = tk.Frame(metrics, bg=CARD, padx=18, pady=14)
            card.grid(row=0, column=index, sticky="ew", padx=(0 if index == 0 else 8, 0))
            self.label(card, title, 9, MUTED, bg=CARD).pack(anchor="w")
            value = self.label(card, "Waiting…", 18, TEXT, bold=True, bg=CARD)
            value.pack(anchor="w", pady=(8, 0))
            self.metrics[title] = value
        video_panel = tk.Frame(body, bg=PANEL, padx=12, pady=12)
        video_panel.grid(row=3, column=0, sticky="nsew")
        video_panel.grid_columnconfigure(0, weight=1)
        video_panel.grid_rowconfigure(1, weight=1)
        self.label(video_panel, "CAMERA 01   /   LIVE VIEW", 10, MUTED, bold=True).grid(
            row=0, column=0, sticky="w", padx=6, pady=(4, 12))
        self.video = tk.Canvas(video_panel, bg="#060b14", highlightthickness=0)
        self.video.grid(row=1, column=0, sticky="nsew")
        self.video_item = self.video.create_image(0, 0, anchor="center")
        self.status = self.label(body, "Starting camera…", 10, MUTED, bg=BG)
        self.status.grid(row=4, column=0, sticky="w", pady=(14, 0))
        self.select("Overview")
        self.root.update()

    @staticmethod
    def label(parent, text, size, color, bold=False, bg=PANEL):
        return tk.Label(parent, text=text, bg=bg, fg=color,
                        font=("Segoe UI", size, "bold" if bold else "normal"), anchor="w")

    def scroll(self, event):
        self.result_canvas.yview_scroll(-int(event.delta / 120), "units")

    def select(self, section):
        self.selected = section
        for name, button in self.buttons.items():
            button.configure(bg="#21443f" if name == section else PANEL,
                             fg=ACCENT if name == section else MUTED)
        for child in self.results.winfo_children():
            child.destroy()
        self.rows.clear()
        groups = list(SECTIONS)[1:] if section == "Overview" else [section]
        for group in groups:
            self.label(self.results, group.upper(), 9, ACCENT, bold=True).pack(
                fill="x", padx=6, pady=(12, 6))
            for title, key in SECTIONS[group]:
                row = tk.Frame(self.results, bg=PANEL)
                row.pack(fill="x", padx=6, pady=5)
                self.label(row, title, 9, MUTED).pack(side="left")
                value = self.label(row, "—", 9, TEXT, bold=True)
                value.pack(side="right")
                self.rows[key] = value
        self.result_canvas.yview_moveto(0)
        self.update_results()

    def update_results(self):
        for key, label in self.rows.items():
            value = self.features.get(key)
            text = "N/A" if value is None else f"{value:.2f}" if isinstance(value, float) else str(value)
            label.configure(text=text, fg=MUTED if value is None else TEXT)

    def show(self, frame, features):
        if self.closed:
            return False
        self.features = features
        self.root.update_idletasks()
        width, height = max(1, self.video.winfo_width()), max(1, self.video.winfo_height())
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        scale = min(width / image.width, height / image.height)
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                             Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(image)
        self.video.coords(self.video_item, width / 2, height / 2)
        self.video.itemconfigure(self.video_item, image=self.photo)
        self.update_results()
        self.metrics["HANDS DETECTED"].configure(text=str(features.get("hand_count", 0)))
        face = features.get("face_landmarks_available")
        self.metrics["FACE LANDMARKS"].configure(text="Available" if face else "Unavailable")
        gaze = features.get("gaze_yaw") is not None
        self.metrics["GAZE TRACKING"].configure(text="Tracking" if gaze else "Unavailable")
        now = time.monotonic()
        sample = 1 / max(now - self.last_frame, 0.001)
        self.fps = sample if self.fps is None else 0.85 * self.fps + 0.15 * sample
        self.last_frame = now
        elapsed = int(now - self.started)
        self.status.configure(text=f"Session  {elapsed // 60:02d}:{elapsed % 60:02d}     •     {self.fps:.1f} FPS"
                                   f"     •     {frame.shape[1]} × {frame.shape[0]}     •     Esc / Q to exit")
        self.root.update()
        return not self.closed

    def close(self):
        if not self.closed:
            self.closed = True
            self.root.destroy()
