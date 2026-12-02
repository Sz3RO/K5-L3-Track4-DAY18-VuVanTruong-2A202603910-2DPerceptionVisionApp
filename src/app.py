"""App realtime: ảnh/webcam → xác suất va chạm → cảnh báo sau N frame.

Model là MobileNetV3 đã fine-tune trên dữ liệu Kaggle (models/collision.pt).
YOLO không còn được dùng trong phiên bản này.

Chạy:
    .venv/bin/python src/app.py --source 0 --save
    .venv/bin/python src/app.py --image-dir data/kaggle/splits/test --save --no-show
"""
from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms

from common import DEMO, ensure_dirs, load_config, write_csv
from train import build_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default="0", help="0 = webcam, hoặc đường dẫn video")
    p.add_argument("--image-dir", default=None, help="Chạy demo bằng chuỗi ảnh trong thư mục này")
    p.add_argument("--model", default="models/collision.pt")
    p.add_argument("--config", default="models/config.json")
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--save", action="store_true")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--temporal", action="store_true", help="Dùng model 3-frame (cấu hình cuối)")
    p.add_argument("--fps", type=float, default=5.0, help="FPS khi chạy từ image-dir")
    return p.parse_args()


def make_transform(cfg: dict) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((int(cfg["img_size"]), int(cfg["img_size"]))),
        transforms.ToTensor(),
        transforms.Normalize(cfg["mean"], cfg["std"]),
    ])


def load_frames(args, root: Path):
    """Trả về generator các ảnh BGR."""
    if args.image_dir:
        folder = root / args.image_dir
        paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if not paths:
            print(f"Không thấy ảnh trong {folder}")
            return iter(()), args.fps, None
        h = w = None
        for p in paths:
            img = cv2.imread(str(p))
            if img is None:
                continue
            h, w = img.shape[:2]
            break
        return (cv2.imread(str(p)) for p in paths if cv2.imread(str(p)) is not None), args.fps, (w, h)

    source = int(args.source) if args.source.isdigit() else str(root / args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Không mở được nguồn: {args.source}")
        return iter(()), 30.0, None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    def gen():
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame
        finally:
            cap.release()

    return gen(), fps, (w, h)


def main() -> int:
    args = parse_args()
    ensure_dirs()
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.temporal:
        from temporal import build_temporal_model, stack_frames
        model = build_temporal_model()
        frame_buffer: deque[np.ndarray] = deque(maxlen=3)
    else:
        model = build_model(len(cfg["classes"]))
        transform = make_transform(cfg)
    model.load_state_dict(torch.load(root / args.model, map_location="cpu"))
    model.to(device).eval()
    collision_idx = int(cfg.get("collision_idx", cfg["classes"].index("collision")))
    threshold = float(cfg["threshold"])
    n_frames = int(cfg["n_frames"])
    cooldown = float(cfg["cooldown_s"])

    frames, fps, size = load_frames(args, root)
    if size is None:
        return 1
    w, h = size

    writer = None
    if args.save:
        writer = cv2.VideoWriter(str(DEMO / "app-output.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        print(f"Lưu demo: {DEMO / 'app-output.mp4'}")

    recent: deque[bool] = deque(maxlen=n_frames)
    last_alert = -1e9
    alerts: list[float] = []
    saved = 0
    idx = 0
    t0 = time.time()

    for frame in frames:
        if args.max_frames and idx >= args.max_frames:
            break
        t = idx / fps
        if args.temporal:
            frame_buffer.append(frame)
            if len(frame_buffer) < 3:
                continue
            x = stack_frames(list(frame_buffer), int(cfg["img_size"])).to(device)
        else:
            rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            x = transform(rgb).unsqueeze(0).to(device)
        with torch.no_grad():
            prob = float(torch.softmax(model(x), dim=1)[0, collision_idx])

        recent.append(prob >= threshold)
        is_alert = (len(recent) == n_frames and all(recent)
                    and (t - last_alert) >= cooldown)
        if is_alert:
            alerts.append(t)
            last_alert = t

        view = frame.copy()
        if args.save:
            # Làm mờ phần dưới khung hình để giảm nguy cơ lộ biển số khi chia sẻ demo.
            lower = int(h * 0.7)
            view[lower:, :, :] = cv2.GaussianBlur(view[lower:, :, :], (0, 0), 9)
            if is_alert and saved < 20:
                cv2.imwrite(str(DEMO / f"alert_{saved:02d}.jpg"), view)
                saved += 1
        color = (0, 0, 255) if is_alert else (255, 255, 0)
        label = "COLLISION!" if is_alert else f"p={prob:.2f}"
        cv2.putText(view, label, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
        cv2.putText(view, f"frame {idx}  t={t:.1f}s", (16, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if writer is not None:
            writer.write(view)
        if not args.no_show:
            cv2.imshow("Collision app", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if idx % 50 == 0:
            print(f"frame={idx} t={t:.1f}s p={prob:.3f} alerts={len(alerts)}", flush=True)
        idx += 1

    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    if args.save:
        write_csv(DEMO / "events.csv", [{"t_sec": f"{t:.3f}"} for t in alerts], ["t_sec"])
    elapsed = max(time.time() - t0, 1e-6)
    print(f"Xử lý {idx} ảnh/frame trong {elapsed:.1f}s (~{idx / elapsed:.1f} FPS)")
    print(f"Cảnh báo: {len(alerts)} tại {[round(t, 2) for t in alerts]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
