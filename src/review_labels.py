"""Tạo contact sheet để rà soát toàn bộ nhãn test bằng mắt.

Không dùng output của model để tạo/sửa nhãn. Mỗi ảnh được làm mờ phần dưới
trước khi đưa vào contact sheet. Chạy:

    .venv/bin/python src/review_labels.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from common import DOCS, SPLITS

OUT = DOCS / "label-review"
COLS, ROWS = 6, 5
PER_SHEET = COLS * ROWS
CELL_W, CELL_H = 260, 150


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    items = []
    for cls, label in (("collision", "collision"), ("normal", "normal")):
        for p in sorted((SPLITS / "test" / cls).glob("*.jpg"), key=lambda p: int(p.stem)):
            items.append((p, label, int(p.stem)))
    items.sort(key=lambda t: t[2])
    print(f"Tổng ảnh test cần rà: {len(items)}")

    index_rows = []
    for sheet_idx, start in enumerate(range(0, len(items), PER_SHEET), 1):
        batch = items[start:start + PER_SHEET]
        sheet = np.full((ROWS * CELL_H, COLS * CELL_W, 3), 255, dtype=np.uint8)
        for k, (path, label, image_id) in enumerate(batch):
            r, c = divmod(k, COLS)
            img = cv2.imread(str(path))
            if img is None:
                continue
            img = cv2.resize(img, (CELL_W, CELL_H - 20))
            img[int(img.shape[0] * 0.62):, :, :] = cv2.GaussianBlur(
                img[int(img.shape[0] * 0.62):, :, :], (0, 0), 8)
            x0, y0 = c * CELL_W, r * CELL_H
            sheet[y0:y0 + img.shape[0], x0:x0 + CELL_W] = img
            text = f"{image_id:05d} {label[:4]}"
            cv2.putText(sheet, text, (x0 + 4, y0 + CELL_H - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
            index_rows.append({"sheet": f"sheet_{sheet_idx:02d}.jpg",
                               "image": path.name, "label": label,
                               "source": path.relative_to(SPLITS).as_posix()})
        name = f"sheet_{sheet_idx:02d}.jpg"
        cv2.imwrite(str(OUT / name), sheet)
        print(f"Đã tạo {name} ({len(batch)} ảnh)")
    with (OUT / "index.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["sheet", "image", "label", "source"])
        w.writeheader()
        w.writerows(index_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
