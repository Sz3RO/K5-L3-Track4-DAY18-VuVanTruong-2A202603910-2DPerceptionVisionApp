"""Dataset và model cho cấu hình temporal: 3 frame liên tiếp trong cùng khối nguồn.

Giả thuyết ban đầu: va chạm diễn ra theo thời gian, nên một ảnh tĩnh thường không
thể hiện rõ. Mạng dùng chung backbone MobileNetV3 cho 3 frame rồi lấy trung bình
đặc trưng trước khi phân loại.
"""
from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset
from torchvision import models

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
STACK = 3
BLOCK = 10


def normalize_values():
    return (IMAGENET_MEAN * STACK, IMAGENET_STD * STACK)


class StackedFrames(Dataset):
    def __init__(self, root: Path, split: str, size: int = 224,
                 augment: bool = False, stack: int = STACK):
        self.samples: list[tuple[list[Path], int]] = []
        self.size = size
        self.augment = augment
        self.stack = stack
        base = Path(root) / split
        for cls, label in (("collision", 1), ("normal", 0)):
            files = sorted((base / cls).glob("*.jpg"),
                           key=lambda p: int(p.stem))
            groups: dict[int, list[Path]] = defaultdict(list)
            for p in files:
                groups[int(p.stem) // BLOCK].append(p)
            for paths in groups.values():
                paths.sort(key=lambda p: int(p.stem))
                for i in range(len(paths) - stack + 1):
                    # Ba ảnh liên tiếp trong cùng khối nguồn và cùng lớp.
                    self.samples.append((paths[i:i + stack], label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        paths, label = self.samples[idx]
        frames = []
        for p in paths:
            img = Image.open(p).convert("RGB").resize((self.size, self.size))
            arr = np.asarray(img, dtype=np.float32) / 255.0
            frames.append(torch.from_numpy(arr).permute(2, 0, 1))
        x = torch.cat(frames, dim=0)  # 9 x H x W

        if self.augment:
            if random.random() < 0.5:
                x = torch.flip(x, dims=[2])
            brightness = random.uniform(0.85, 1.15)
            contrast = random.uniform(0.85, 1.15)
            mean = x.mean(dim=(1, 2), keepdim=True)
            x = (x - mean) * contrast + mean
            x = x * brightness

        mean, std = normalize_values()
        mean_t = torch.tensor(mean).view(-1, 1, 1)
        std_t = torch.tensor(std).view(-1, 1, 1)
        x = (x - mean_t) / std_t
        return x, label


def build_temporal_model(n_classes: int = 2) -> nn.Module:
    net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    feat_dim = net.classifier[0].in_features  # 576 sau avgpool
    net.classifier = nn.Identity()

    class TemporalNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = net
            self.head = nn.Linear(feat_dim, n_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b = x.shape[0]
            frames = x.view(b, STACK, 3, x.shape[2], x.shape[3])
            feats = [self.backbone(frames[:, i]) for i in range(STACK)]
            pooled = torch.stack(feats, dim=1).mean(dim=1)
            return self.head(pooled)

    return TemporalNet()


def stack_frames(frames: list[np.ndarray], size: int) -> torch.Tensor:
    """Chuyển danh sách ảnh BGR thành tensor 9 kênh đã chuẩn hóa cho app."""
    tensors = []
    import cv2
    for frame in frames:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb).resize((size, size))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
    x = torch.cat(tensors, dim=0)
    mean, std = normalize_values()
    mean_t = torch.tensor(mean).view(-1, 1, 1)
    std_t = torch.tensor(std).view(-1, 1, 1)
    return ((x - mean_t) / std_t).unsqueeze(0)
