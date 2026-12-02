"""Đo xác suất va chạm theo TỪNG ẢNH cho cả model một ảnh và model 3 frame.

Ảnh có ID liên tiếp trong dataset phần lớn không cùng một video, nên đơn vị đo
trung thực cho app là từng ảnh. Model 3 frame lấy trung bình đặc trưng của 3 frame;
đưa cùng một ảnh lặp 3 lần thì trung bình đó đúng bằng đặc trưng của ảnh ấy, tức
là dự đoán cho riêng ảnh đó.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from temporal import IMAGENET_MEAN, IMAGENET_STD, build_temporal_model
from train import build_model, frame_metrics

THRESHOLDS = np.round(np.arange(0.20, 0.81, 0.05), 2)


def list_split(root: Path, split: str) -> list[tuple[Path, int]]:
    """Danh sách (đường dẫn, nhãn) với nhãn 1 = collision, 0 = normal."""
    items: list[tuple[Path, int]] = []
    for cls, label in (("collision", 1), ("normal", 0)):
        items += [(p, label) for p in sorted((Path(root) / split / cls).glob("*.jpg"))]
    return items


def load_model(kind: str, weights: Path, device: torch.device) -> torch.nn.Module:
    model = build_temporal_model() if kind == "temporal" else build_model(2)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    return model.to(device).eval()


def to_tensor(img: Image.Image, size: int) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB").resize((size, size)), dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def predict_images(model: torch.nn.Module, kind: str, paths: list[Path], size: int,
                   collision_idx: int, device: torch.device, batch: int = 64) -> np.ndarray:
    probs: list[float] = []
    for i in range(0, len(paths), batch):
        x = torch.stack([to_tensor(Image.open(p), size) for p in paths[i:i + batch]])
        if kind == "temporal":
            x = x.repeat(1, 3, 1, 1)  # cùng một ảnh cho cả 3 vị trí frame
        p = torch.softmax(model(x.to(device)), dim=1)[:, collision_idx]
        probs.extend(p.cpu().numpy().tolist())
    return np.asarray(probs)


def pick_threshold(probs: np.ndarray, labels: np.ndarray, recall_target: float):
    """Ưu tiên đạt recall mục tiêu, rồi tối đa F1, rồi accuracy. Chỉ gọi trên val."""
    best = None
    for thr in THRESHOLDS:
        met = frame_metrics(probs, labels, 1, float(thr))
        key = (met["recall"] >= recall_target, met["f1"], met["accuracy"])
        if best is None or key > best[0]:
            best = (key, float(thr), met)
    return best[1], best[2]
