"""App phát hiện va chạm realtime từ webcam hoặc video.

Kết hợp:
- YOLO11n + ByteTrack để tìm và theo dõi vật thể (pretrained, không tự train);
- bộ phân loại va chạm tự train trên clip của bạn (models/collision.pt);
- cảnh báo sau N frame liên tiếp vượt ngưỡng, có cooldown.

Chạy:
    .venv/bin/python src/app.py --source 0 --save
    .venv/bin/python src/app.py --source data/videos/test_01.mp4 --save --no-show
"""
from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from common import (
    DEMO,
    FEATURES,
    ensure_dirs,
    frame_features,
    load_config,
    standardize,
    write_csv,
)
from train import CollisionNet


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default="0", help="0 = webcam, hoặc đường dẫn video")
    p.add_argument("--weights", default=None)
    p.add_argument("--model", default="models/collision.pt")
    p.add_argument("--config", default="models/config.json")
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--save", action="store_true", help="Lưu output video và ảnh vào docs/demo/")
    p.add_argument("--max-frames", type=int, default=0, help="0 = chạy tới hết")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ensure_dirs()
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / args.config)
    weights = args.weights or cfg["detector"]

    detector = YOLO(str(root / weights) if (root / weights).exists() else weights)
    net = CollisionNet()
    state = torch.load(root / args.model, map_location="cpu")
    net.load_state_dict(state)
    net.eval()

    source = int(args.source) if args.source.isdigit() else str(root / args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Không mở được nguồn: {args.source}")
        return 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    diag = float(np.hypot(w, h)) or 1.0

    writer = None
    if args.save:
        out_path = DEMO / "app-output.mp4"
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        print(f"Lưu video demo: {out_path}")

    n_frames = int(cfg["n_frames"])
    p_thr = float(cfg["p_threshold"])
    cooldown = float(cfg["cooldown_s"])
    recent: deque[bool] = deque(maxlen=n_frames)
    prev_pairs: dict[tuple[int, int], float] = {}
    last_alert = -1e9
    alerts: list[float] = []
    saved = 0
    idx = 0
    t0 = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if args.max_frames and idx >= args.max_frames:
            break
        t = idx / fps

        result = detector.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=cfg["classes"],
            conf=float(cfg["det_conf"]),
            imgsz=int(cfg["imgsz"]),
            device=cfg.get("device", 0),
            verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            xyxy = np.zeros((0, 4), dtype=np.float32)
            ids = np.zeros(0, dtype=int)
            conf = np.zeros(0, dtype=np.float32)
        else:
            xyxy = boxes.xyxy.cpu().numpy().astype(np.float32)
            ids = (boxes.id.cpu().numpy().astype(int) if boxes.id is not None
                   else np.arange(len(xyxy), dtype=int))
            conf = boxes.conf.cpu().numpy().astype(np.float32)

        vec, prev_pairs = frame_features(xyxy, ids, conf, prev_pairs, diag)
        x = standardize(vec.reshape(1, -1), cfg)
        with torch.no_grad():
            prob = float(net(torch.from_numpy(x))[0])

        recent.append(prob >= p_thr)
        is_alert = len(recent) == n_frames and all(recent) and (t - last_alert) >= cooldown
        if is_alert:
            alerts.append(t)
            last_alert = t
            if args.save and saved < 20:
                cv2.imwrite(str(DEMO / f"alert_{saved:02d}.jpg"), frame)
                saved += 1

        view = frame.copy()
        for i, box in enumerate(xyxy):
            p1 = (int(box[0]), int(box[1]))
            p2 = (int(box[2]), int(box[3]))
            cv2.rectangle(view, p1, p2, (0, 255, 0), 2)
            cv2.putText(view, f"id{int(ids[i])}", (p1[0], max(16, p1[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        label = "COLLISION!" if is_alert else f"p={prob:.2f}"
        color = (0, 0, 255) if is_alert else (255, 255, 0)
        cv2.putText(view, label, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
        cv2.putText(view, f"frame {idx}  t={t:.1f}s", (16, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if writer is not None:
            writer.write(view)
        if not args.no_show:
            cv2.imshow("Collision app", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if idx % 100 == 0:
            print(f"frame={idx} t={t:.1f}s p={prob:.3f} alerts={len(alerts)}", flush=True)
        idx += 1

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    if args.save:
        write_csv(DEMO / "events.csv",
                  [{"t_sec": f"{t:.3f}"} for t in alerts], ["t_sec"])
    elapsed = max(time.time() - t0, 1e-6)
    print(f"Xử lý {idx} frame trong {elapsed:.1f}s (~{idx / elapsed:.1f} FPS)")
    print(f"Sự kiện cảnh báo: {len(alerts)} tại {[round(t, 2) for t in alerts]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
