"""Kiểm rò rỉ giữa test và train, và kiểm giả định "ID liên tiếp = cùng video".

1. Với mỗi ảnh test, tìm ảnh train gần nhất theo difference hash 256 bit; báo các
   cặp có khoảng cách Hamming <= 40 (gần trùng).
2. Ghép 3 hàng ảnh có ID liên tiếp vào docs/consecutive-ids.jpg để xem bằng mắt.

Chạy:
    .venv/bin/python src/check_leakage.py
"""
from __future__ import annotations

import csv

import cv2
import numpy as np
from PIL import Image

from common import DOCS, KAGGLE
from privacy import anonymize


def dhash(path) -> np.ndarray:
    a = np.asarray(Image.open(path).convert("L").resize((17, 16)), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def main() -> int:
    rows = list(csv.DictReader(open(KAGGLE / "labels.csv", encoding="utf-8")))
    hashes = {r["path"]: dhash(KAGGLE / r["path"]) for r in rows}
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    T = np.array([hashes[r["path"]] for r in train])
    close = []
    for r in test:
        d = (T != hashes[r["path"]]).sum(1)
        i = int(d.argmin())
        if d[i] <= 40:
            close.append((int(d[i]), r["path"], train[i]["path"]))
    lines = ["# Kiểm rò rỉ test ↔ train (dhash 256 bit, ngưỡng Hamming <= 40)", "",
             f"Ảnh test: {len(test)} · ảnh train: {len(train)} · cặp gần trùng: {len(close)}"]
    lines += [f"- {a} ↔ {b} (khoảng cách {d})" for d, a, b in sorted(close)]

    by_id = {int(r["path"][-9:-4]): r for r in rows}
    strips = []
    for start in (7120, 2580, 1150):
        ids = [i for i in sorted(by_id) if start <= i < start + 12][:6]
        ims = []
        for i in ids:
            r = by_id[i]
            im = cv2.resize(anonymize(cv2.imread(str(KAGGLE / r["path"]))), (320, 180))
            cv2.putText(im, f"{i:05d} {r['label'][:4]} {r['split']}", (5, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            ims.append(im)
        ims += [np.zeros((180, 320, 3), np.uint8)] * (6 - len(ims))
        strips.append(np.hstack(ims))
    cv2.imwrite(str(DOCS / "consecutive-ids.jpg"), np.vstack(strips))
    lines += ["", "Ảnh ID liên tiếp: docs/consecutive-ids.jpg. Phần lớn là cảnh khác nhau",
              "(ngày/đêm, đường khác). Một số ảnh như 07126–07128 có thể cùng một chuyến xe;",
              "dhash chỉ bắt ảnh gần trùng, không bắt được rò rỉ kiểu này giữa hai khối kề nhau."]
    (DOCS / "leakage-check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
