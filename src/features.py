"""Trích đặc trưng hình học từ video bằng YOLO11n + ByteTrack.

Không huấn luyện ở bước này: YOLO11n pretrained chỉ đóng vai trò detector,
còn mô hình va chạm được train ở train.py trên chính clip của bạn.

Chạy:
    .venv/bin/python src/features.py --frame-stride 2
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from common import (
    FEATURES,
    VIDEOS,
    DATA,
    ensure_dirs,
    frame_features,
    read_csv,
    split_from_name,
    write_csv,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video-dir", type=str, default=str(VIDEOS))
    p.add_argument("--out", type=str, default=str(DATA / "features.csv"))
    p.add_argument("--manifest", type=str, default=str(DATA / "manifest.csv"))
    p.add_argument("--weights", type=str, default="yolo11n.pt")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--track-conf", type=float, default=0.40)
    p.add_argument("--classes", type=int, nargs="+", default=[2, 5, 7, 32, 39, 41])
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--frame-stride", type=int, default=2,
                   help="Ghi lại 1 dòng mỗi N frame (tracking vẫn chạy mọi frame).")
    p.add_argument("--tracker", type=str, default="bytetrack.yaml")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ensure_dirs()
    video_dir = Path(args.video_dir)
    videos = sorted([p for p in video_dir.iterdir()
                     if p.suffix.lower() in {".mp4", ".mov", ".avi", ".webm", ".mkv"}])
    if not videos:
        print(f"Không thấy video trong {video_dir}. Hãy copy clip vào data/videos/ (train_*, val_*, test_*).")
        return 1

    model = YOLO(args.weights)
    rows: list[dict] = []
    manifest: list[dict] = []

    for video in videos:
        split = split_from_name(video.name)
        if split == "unassigned":
            print(f"BỎ QUA {video.name}: tên phải bắt đầu bằng train_, val_ hoặc test_.")
            continue
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        duration = n_frames / fps if fps else 0.0

        results = model.track(
            source=str(video),
            stream=True,
            persist=True,
            tracker=args.tracker,
            classes=args.classes,
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
        )

        prev_pairs: dict[tuple[int, int], float] = {}
        kept = 0
        for idx, result in enumerate(results):
            h, w = result.orig_shape
            diag = float(np.hypot(w, h)) or 1.0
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
            if idx % max(1, args.frame_stride) == 0:
                row = {
                    "video": video.name,
                    "split": split,
                    "frame": idx,
                    "t_sec": f"{idx / fps:.3f}",
                }
                row.update({name: f"{float(v):.6f}" for name, v in zip(FEATURES, vec)})
                rows.append(row)
                kept += 1

        manifest.append({
            "video": video.name,
            "split": split,
            "fps": f"{fps:.3f}",
            "n_frames": n_frames,
            "duration_s": f"{duration:.3f}",
        })
        print(f"{video.name}: split={split}, frames={n_frames}, "
              f"duration={duration:.1f}s, dòng đặc trưng={kept}")

    write_csv(args.manifest, manifest,
              ["video", "split", "fps", "n_frames", "duration_s"])
    write_csv(args.out, rows,
              ["video", "split", "frame", "t_sec"] + FEATURES)
    print(f"Đã ghi {len(rows)} dòng vào {args.out}")
    print(f"Manifest: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
