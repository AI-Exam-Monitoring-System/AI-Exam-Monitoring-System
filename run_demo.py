import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / ".deps"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
os.environ.setdefault("UNIFACE_CACHE_DIR", str(ROOT / ".uniface"))
runpy.run_path(str(ROOT / "main.py"), run_name="__main__")
