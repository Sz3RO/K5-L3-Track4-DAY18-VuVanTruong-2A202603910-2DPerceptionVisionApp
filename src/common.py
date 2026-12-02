"""Tiện ích chung cho app phân loại va chạm từ dataset Kaggle.

Giữ lại phần logic cảnh báo và metric theo sự kiện để app không chớp theo frame.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
KAGGLE = DATA / "kaggle"
SPLITS = KAGGLE / "splits"
MODELS = ROOT / "models"
DOCS = ROOT / "docs"
DEMO = DOCS / "demo"
ERRORS = DOCS / "errors"

CLASSES = ["collision", "normal"]

DEFAULT_CONFIG = {
    "dataset": "mdfahimbinamin/car-crash-or-collision-prediction-dataset",
    "license": "Apache 2.0",
    "source": "BDD100K dashcam frames",
    "model": "mobilenet_v3_small",
    "img_size": 224,
    "batch": 64,
    "threshold": 0.50,
    "n_frames": 3,
    "cooldown_s": 0.8,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "classes": CLASSES,
}


def ensure_dirs() -> None:
    for folder in (DATA, KAGGLE, SPLITS, MODELS, DOCS, DEMO, ERRORS):
        folder.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> list[dict[str, str]]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict], fieldnames: Iterable[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def events_from_probs(
    probs: np.ndarray,
    times: np.ndarray,
    n_frames: int,
    threshold: float,
    cooldown_s: float,
) -> list[float]:
    """Cảnh báo sau N frame liên tiếp vượt ngưỡng, kèm cooldown."""
    probs = np.asarray(probs, dtype=float)
    times = np.asarray(times, dtype=float)
    flags = probs >= threshold
    run = 0
    alerts: list[float] = []
    last_alert = -1e9
    for flag, t in zip(flags, times):
        run = run + 1 if flag else 0
        if run >= n_frames and float(t) - last_alert >= cooldown_s:
            alerts.append(float(t))
            last_alert = float(t)
            run = 0
    return alerts


def match_events(pred: list[float], truth: list[float], tol: float) -> tuple[int, int, int]:
    used = [False] * len(pred)
    tp = 0
    for gt in truth:
        candidates = [(abs(p - gt), i) for i, p in enumerate(pred)
                      if not used[i] and abs(p - gt) <= tol]
        if candidates:
            _, idx = min(candidates)
            used[idx] = True
            tp += 1
    return tp, len(pred) - tp, len(truth) - tp


def event_metrics(pred: list[float], truth: list[float], duration_s: float,
                  tol: float) -> dict[str, float]:
    tp, fp, fn = match_events(pred, truth, tol)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    minutes = max(duration_s, 1e-6) / 60.0
    return {
        "tp": float(tp), "fp": float(fp), "fn": float(fn),
        "precision": precision, "recall": recall, "f1": f1,
        "false_alarms_per_min": fp / minutes,
    }


def load_config(path: Path | None = None) -> dict:
    path = Path(path) if path else MODELS / "config.json"
    cfg = dict(DEFAULT_CONFIG)
    if path.exists():
        cfg.update(json.loads(path.read_text(encoding="utf-8")))
    return cfg


def save_config(cfg: dict, path: Path | None = None) -> None:
    path = Path(path) if path else MODELS / "config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")


def to_h264(path: Path) -> None:
    """OpenCV ghi codec mp4v mà trình duyệt/GitHub không phát được; chuyển sang H.264."""
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        print("Không có ffmpeg: video giữ codec mp4v, có thể không xem được trên trình duyệt.")
        return
    tmp = path.with_suffix(".h264.mp4")
    res = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-c:v", "libx264",
                          "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart",
                          str(tmp)])
    if res.returncode == 0:
        tmp.replace(path)
