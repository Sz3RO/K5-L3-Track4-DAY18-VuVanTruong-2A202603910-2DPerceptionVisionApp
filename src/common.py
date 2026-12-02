"""Tiện ích dùng chung cho pipeline phát hiện va chạm (Lab N18).

Mọi file trong src/ đều import từ module này để đảm bảo:
- cùng một công thức đặc trưng lúc train và lúc chạy app;
- cùng một logic cảnh báo (N frame liên tiếp + cooldown);
- cùng một cách tính metric theo sự kiện (không theo từng frame).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
VIDEOS = DATA / "videos"
FRAMES = DATA / "frames"
MODELS = ROOT / "models"
DOCS = ROOT / "docs"
DEMO = DOCS / "demo"
ERRORS = DOCS / "errors"

FEATURES = ["gap", "dist", "iou", "approach", "speed", "nobj", "conf"]

# COCO ids: car, bus, truck, sports ball, bottle, cup.
# Đổi ở models/config.json nếu bạn quay bằng vật thể khác.
DEFAULT_CLASSES = [2, 5, 7, 32, 39, 41]

DEFAULT_CONFIG = {
    "detector": "yolo11n.pt",
    "imgsz": 640,
    "det_conf": 0.25,
    "track_conf": 0.40,
    "classes": DEFAULT_CLASSES,
    "device": 0,
    "p_threshold": 0.5,
    "n_frames": 3,
    "cooldown_s": 0.8,
    "match_tolerance_s": 0.5,
    "pos_window_s": 0.60,
    "neg_margin_s": 1.00,
    "scaler_mean": [0.0] * len(FEATURES),
    "scaler_std": [1.0] * len(FEATURES),
}


def ensure_dirs() -> None:
    for folder in (DATA, VIDEOS, FRAMES, MODELS, DOCS, DEMO, ERRORS):
        folder.mkdir(parents=True, exist_ok=True)


def split_from_name(name: str) -> str:
    """Tên clip quyết định split: train_*, val_*, test_*.

    Chia theo nguồn (mỗi clip là một nguồn quay) ngay từ lúc đặt tên,
    trước mọi augmentation — đúng quy định RULES.md / CHECKPOINTS.md.
    """
    low = name.lower()
    for key in ("train", "val", "test"):
        if low.startswith(key):
            return key
    return "unassigned"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not Path(path).exists():
        return []
    with Path(path).open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict], fieldnames: Iterable[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def append_csv_row(path: Path, row: dict, fieldnames: Iterable[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def frame_features(
    xyxy: np.ndarray,
    ids: np.ndarray,
    conf: np.ndarray,
    prev_pairs: dict[tuple[int, int], float],
    diag: float,
) -> tuple[np.ndarray, dict[tuple[int, int], float]]:
    """Trích 7 đặc trưng từ các box đang tracked trong một frame.

    gap      : khoảng hở nhỏ nhất giữa cặp vật gần nhất (đã chuẩn hoá)
    dist     : khoảng cách tâm của cặp gần nhất / đường chéo ảnh
    iou      : IoU của cặp gần nhất
    approach : (khoảng cách frame trước - frame này) > 0 khi đang lại gần
    speed    : |approach|
    nobj     : số vật thể đang tracked
    conf     : confidence trung bình
    """
    n = len(xyxy)
    if n == 0:
        vec = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return vec, {}

    centers = np.column_stack(((xyxy[:, 0] + xyxy[:, 2]) / 2.0,
                               (xyxy[:, 1] + xyxy[:, 3]) / 2.0))
    radii = np.sqrt(np.maximum(
        (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]), 0.0) / np.pi)
    mean_conf = float(np.mean(conf)) if len(conf) else 0.0

    if n == 1:
        vec = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 1.0, mean_conf], dtype=np.float32)
        return vec, {}

    new_pairs: dict[tuple[int, int], float] = {}
    best_gap = float("inf")
    best = (1.0, 1.0, 0.0, 0.0, 0.0)
    for i in range(n):
        for j in range(i + 1, n):
            key = (int(ids[i]), int(ids[j]))
            d = float(np.linalg.norm(centers[i] - centers[j]))
            new_pairs[key] = d
            gap = max(0.0, d - radii[i] - radii[j]) / diag
            iou = box_iou(xyxy[i], xyxy[j])
            prev = prev_pairs.get(key, prev_pairs.get((key[1], key[0])))
            approach = ((prev - d) / diag) if prev is not None else 0.0
            if gap < best_gap:
                best_gap = gap
                best = (gap, d / diag, iou, approach, abs(approach))

    gap, dist, iou, approach, speed = best
    vec = np.array([gap, dist, iou, approach, speed, float(n), mean_conf], dtype=np.float32)
    return vec, new_pairs


def events_from_probs(
    probs: np.ndarray,
    times: np.ndarray,
    n_frames: int,
    threshold: float,
    cooldown_s: float,
) -> list[float]:
    """Cảnh báo sau N frame liên tiếp vượt ngưỡng, có cooldown.

    Logic này ngăn cảnh báo chớp theo từng frame (đúng lời khuyên của rubric).
    """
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
    """Khớp sự kiện dự đoán với sự kiện thật trong dung sai `tol` giây."""
    used = [False] * len(pred)
    tp = 0
    for gt in truth:
        candidates = [(abs(p - gt), i) for i, p in enumerate(pred)
                      if not used[i] and abs(p - gt) <= tol]
        if candidates:
            _, idx = min(candidates)
            used[idx] = True
            tp += 1
    fp = len(pred) - tp
    fn = len(truth) - tp
    return tp, fp, fn


def event_metrics(
    pred: list[float],
    truth: list[float],
    duration_s: float,
    tol: float,
) -> dict[str, float]:
    tp, fp, fn = match_events(pred, truth, tol)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    minutes = max(duration_s, 1e-6) / 60.0
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_alarms_per_min": fp / minutes,
        "alerts_per_min": len(pred) / minutes,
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


def standardize(x: np.ndarray, cfg: dict) -> np.ndarray:
    mean = np.asarray(cfg["scaler_mean"], dtype=np.float32)
    std = np.asarray(cfg["scaler_std"], dtype=np.float32)
    std = np.where(std < 1e-6, 1.0, std)
    return (np.asarray(x, dtype=np.float32) - mean) / std
