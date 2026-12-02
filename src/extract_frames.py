"""Trích frame đại diện để xem ảnh lỗi / làm ảnh demo / hỗ trợ gán nhãn."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from common import FRAMES, VIDEOS, ensure_dirs, split_from_name, write_csv


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video-dir", default=str(VIDEOS))
    p.add_argument("--stride", type=int, default=15)
    p.add_argument("--width", type=int, default=480)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ensure_dirs()
    videos = sorted(p for p in Path(args.video_dir).iterdir()
                    if p.suffix.lower() in {".mp4", ".mov", ".avi", ".webm", ".mkv"})
    if not videos:
        print("Không có video trong data/videos/.")
        return 1
    index_rows: list[dict] = []
    for video in videos:
        split = split_from_name(video.name)
        if split == "unassigned":
            continue
        out_dir = FRAMES / video.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        i = 0
        thumbs = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % max(1, args.stride) == 0:
                path = out_dir / f"f{i:05d}.jpg"
                cv2.imwrite(str(path), frame)
                index_rows.append({"video": video.name, "frame": i,
                                   "t_sec": f"{i / fps:.3f}", "path": str(path.relative_to(path.parents[2]))})
                small = cv2.resize(frame, (args.width, int(frame.shape[0] * args.width / frame.shape[1])))
                thumbs.append(small)
            i += 1
        cap.release()
        if thumbs:
            cols = 4
            rows = int(np.ceil(len(thumbs) / cols))
            cell_h = thumbs[0].shape[0]
            cell_w = thumbs[0].shape[1]
            sheet = np.full((rows * cell_h, cols * cell_w, 3), 255, dtype=np.uint8)
            for k, thumb in enumerate(thumbs):
                r, c = divmod(k, cols)
                sheet[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w] = thumb
            cv2.imwrite(str(out_dir / "_contact.jpg"), sheet)
            print(f"{video.name}: {len(thumbs)} frame, contact sheet = {out_dir / '_contact.jpg'}")
    write_csv(FRAMES.parent / "frames_index.csv", index_rows,
              ["video", "frame", "t_sec", "path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
