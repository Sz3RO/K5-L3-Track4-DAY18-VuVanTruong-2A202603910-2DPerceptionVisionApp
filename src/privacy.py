"""Làm mờ biển số và người trước khi lưu ảnh hoặc video demo.

Dùng YOLO11n pretrained (COCO) chỉ để tìm xe và người: làm mờ 65% phía dưới mỗi box xe
(vùng biển số), toàn bộ box người (khuôn mặt) và dải dưới khung hình (nắp capo).
Model này không tham gia phân loại va chạm.
"""
from __future__ import annotations

import cv2
import numpy as np

VEHICLES = {2, 3, 5, 7}  # car, motorcycle, bus, truck
PERSON = 0
_detector = None


def _get_detector():
    global _detector
    if _detector is None:
        from ultralytics import YOLO
        _detector = YOLO("yolo11n.pt")  # tự tải nếu chưa có
    return _detector


def _blur(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, sigma: float) -> None:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 > 2 and y2 - y1 > 2:
        img[y1:y2, x1:x2] = cv2.GaussianBlur(img[y1:y2, x1:x2], (0, 0), sigma)


def anonymize(img: np.ndarray, conf: float = 0.15) -> np.ndarray:
    """Trả về bản sao đã làm mờ biển số, người và nắp capo."""
    out = img.copy()
    h = out.shape[0]
    res = _get_detector().predict(out, conf=conf, verbose=False)[0]
    for box, cls in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy()):
        x1, y1, x2, y2 = box.astype(int)
        if int(cls) == PERSON:
            _blur(out, x1, y1, x2, y2, 10)
        elif int(cls) in VEHICLES:
            _blur(out, x1, y1 + int(0.35 * (y2 - y1)), x2, y2, 12)
    _blur(out, 0, int(h * 0.8), out.shape[1], h, 9)
    return out
