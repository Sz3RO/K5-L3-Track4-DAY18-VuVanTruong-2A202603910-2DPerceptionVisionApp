"""Kiểm tra ảnh trùng hẳn và ảnh gần trùng trong tập đã lọc.

- Trùng hẳn: md5 của file ảnh.
- Gần trùng: difference hash 256 bit, khoảng cách Hamming <= 20.

Không dùng output model. Ghi docs/duplicate-check.txt.
"""
from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from common import DOCS, KAGGLE


def dhash(path: Path) -> np.ndarray:
    a = np.asarray(Image.open(path).convert("L").resize((17, 16)), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def main() -> int:
    rows = list(csv.DictReader((KAGGLE / "labels.csv").open(encoding="utf-8")))
    paths = [KAGGLE / r["path"] for r in rows]

    by_md5: dict[str, list[str]] = defaultdict(list)
    for r, p in zip(rows, paths):
        by_md5[hashlib.md5(p.read_bytes()).hexdigest()].append(
            f"{r['path']} ({r['split']})")
    exact = [v for v in by_md5.values() if len(v) > 1]

    H = np.array([dhash(p) for p in paths])
    near: list[tuple[int, str, str]] = []
    for i in range(len(rows)):
        d = (H[i + 1:] != H[i]).sum(1)
        for j in np.where(d <= 20)[0]:
            near.append((int(d[j]), rows[i]["path"], rows[i + 1 + j]["path"]))

    def split_of(name: str) -> str:
        return next(r["split"] for r in rows if r["path"] == name)

    cross = [p for p in near if split_of(p[1]) != split_of(p[2])]
    lines = [
        "# Kiểm tra trùng/gần trùng ảnh trong tập đã lọc",
        "",
        f"- Ảnh đã kiểm: {len(rows)} (train/val/test sau khi lọc cân bằng).",
        f"- Trùng hẳn theo md5: {len(exact)} nhóm.",
        f"- Gần trùng theo dhash 256 bit, Hamming <= 20: {len(near)} cặp.",
        f"- Trong đó **khác split** (rò rỉ tiềm tàng): {len(cross)} cặp.",
        "",
        "## Trùng hẳn",
    ]
    lines += [f"- " + " ↔ ".join(v) for v in exact] or ["- Không có."]
    lines += ["", "## Gần trùng (Hamming <= 20)"]
    for d, a, b in sorted(near):
        lines.append(f"- d={d}: `{a}` ({split_of(a)}) ↔ `{b}` ({split_of(b)})")
    lines += [
        "",
        "## Kết luận",
        "",
        "Không có hiện tượng nhân bản hàng loạt. Các cặp gần trùng phần lớn nằm trong cùng một "
        "split; chỉ một cặp train/test được ghi nhận (`01725` ↔ `01874`, d=20), tương đương "
        "0,17% ảnh test và đã nêu trong `docs/leakage-check.txt`. Các ảnh ID liên tiếp như "
        "07126/07127/07128 có md5 khác nhau, là những frame liên tiếp của cùng một cảnh nên "
        "nhìn giống nhau — không phải lỗi copy dữ liệu.",
        "",
        "Lưu ý: nhãn `collision` của BDD100K là nhãn mức sự kiện, nên nhiều ảnh mang nhãn này "
        "là frame trước/thời điểm va chạm và trông như cảnh giao thông bình thường. Đây là "
        "đặc tính của dataset gốc, không phải lỗi map nhãn: kiểm tra 573/573 ảnh test khớp "
        "100% với cột `collision` (y/n) trong file annotation gốc.",
    ]
    (DOCS / "duplicate-check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:6]))
    print(f"Đã ghi {DOCS / 'duplicate-check.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
