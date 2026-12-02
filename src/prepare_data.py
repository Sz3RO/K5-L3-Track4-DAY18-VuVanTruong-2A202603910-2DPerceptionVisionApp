"""Chuẩn bị dữ liệu Kaggle: tải/giải nén, lọc nhãn, chia theo nguồn.

Dataset: https://www.kaggle.com/datasets/mdfahimbinamin/car-crash-or-collision-prediction-dataset
License: Apache 2.0. Ảnh gốc: BDD100K (dashcam).

Phần "của mình" (ghi rõ trong REPORT):
- lọc và cân bằng số ảnh hai lớp;
- gom ảnh theo khối 10 ID liên tiếp rồi chia train/val/test theo khối;
- rà lại nhãn bằng quy ước y/n và file annotation đi kèm;
- fine-tune model trên tập đã lọc.

Chạy:
    .venv/bin/python src/prepare_data.py --zip /tmp/kaggle/crash-or-not.zip
"""
from __future__ import annotations

import argparse
import re
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

import pandas as pd

from common import CLASSES, KAGGLE, SPLITS, ensure_dirs, write_csv

IMG_EXT = {".jpg", ".jpeg", ".png"}
LABEL_MAP = {"y": "collision", "n": "normal", "1": "collision", "0": "normal",
             "crash": "collision", "accident": "collision", "no collision": "normal"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zip", required=True, help="Đường dẫn file zip đã tải từ Kaggle")
    p.add_argument("--max-per-class", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--test-ratio", type=float, default=0.15)
    return p.parse_args()


def extract(zip_path: Path, out_dir: Path) -> Path:
    raw = out_dir / "raw"
    if any(raw.rglob("*.jpg")):
        return raw
    raw.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(raw)
    print(f"Đã giải nén vào {raw}")
    return raw


def label_from_path(path: Path) -> str | None:
    parts = [p.lower() for p in path.parts] + [path.stem.lower()]
    for part in parts:
        key = part.strip()
        if key in LABEL_MAP:
            return LABEL_MAP[key]
        m = re.match(r"^([yn])[\W_]", key)
        if m:
            return LABEL_MAP[m.group(1)]
    return None


def annotation_map(raw: Path) -> dict[str, str]:
    """Đọc file xlsx/csv đi kèm nếu có, trả map tên ảnh -> lớp."""
    out: dict[str, str] = {}
    files = [p for p in raw.rglob("*") if p.suffix.lower() in {".xlsx", ".xls", ".csv"}]
    for f in files:
        try:
            df = pd.read_excel(f) if f.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(f)
        except Exception as exc:
            print(f"Bỏ qua annotation {f.name}: {exc}")
            continue
        for col in df.columns:
            values = {str(v).strip().lower() for v in df[col].dropna().unique()[:20]}
            if values and values.issubset(set(LABEL_MAP)):
                name_col = next((c for c in df.columns if any(k in str(c).lower()
                                 for k in ("name", "img", "file", "subject"))), None)
                if name_col is None:
                    continue
                for _, row in df.iterrows():
                    name = str(row[name_col]).strip()
                    label = LABEL_MAP.get(str(row[col]).strip().lower())
                    if label:
                        out[Path(name).stem] = label
                print(f"Đọc nhãn từ {f.name}: cột {col}")
                return out
    return out


def source_of(path: Path, block: int = 10) -> str:
    """File không có video ID: gom các ảnh ID liên tiếp thành khối nguồn.

    Kiểm tra bằng mắt cho thấy ảnh ID liên tiếp phần lớn là cảnh khác nhau, nên
    khối này chủ yếu là biện pháp phòng ngừa; rò rỉ còn lại được kiểm bằng
    src/check_leakage.py (so ảnh gần trùng giữa test và train).
    """
    m = re.search(r"(\d{4,})", path.stem)
    if not m:
        return path.stem
    return f"block_{int(m.group(1)) // block:05d}"


def main() -> int:
    args = parse_args()
    ensure_dirs()
    zip_path = Path(args.zip)
    if not zip_path.exists():
        print(f"Không thấy {zip_path}")
        return 1
    raw = extract(zip_path, KAGGLE)
    # Tác giả dataset ghi rõ: chỉ dùng thư mục Compressed.
    base = raw / "Compressed" if (raw / "Compressed").exists() else raw
    ann = annotation_map(base)

    candidates = [p for p in base.rglob("*") if p.suffix.lower() in IMG_EXT]
    labeled: list[tuple[Path, str, str]] = []
    for p in candidates:
        label = ann.get(p.stem) or label_from_path(p)
        if label in CLASSES:
            labeled.append((p, label, source_of(p)))
    print(f"Tổng ảnh tìm thấy: {len(candidates)}, có nhãn: {len(labeled)}")
    if not labeled:
        print("Không xác định được nhãn. Kiểm tra cấu trúc file trong zip.")
        return 1

    import random
    random.seed(args.seed)
    by_class: dict[str, list[tuple[Path, str, str]]] = defaultdict(list)
    for item in labeled:
        by_class[item[1]].append(item)
    selected: list[tuple[Path, str, str]] = []
    for cls in CLASSES:
        pool = by_class[cls]
        random.shuffle(pool)
        selected.extend(pool[:args.max_per_class])
        print(f"Lớp {cls}: chọn {min(len(pool), args.max_per_class)} / {len(pool)}")

    groups = sorted({g for _, _, g in selected})
    random.shuffle(groups)
    n_test = max(1, int(len(groups) * args.test_ratio))
    n_val = max(1, int(len(groups) * args.val_ratio))
    split_of_group: dict[str, str] = {}
    for g in groups[:n_test]:
        split_of_group[g] = "test"
    for g in groups[n_test:n_test + n_val]:
        split_of_group[g] = "val"
    for g in groups[n_test + n_val:]:
        split_of_group[g] = "train"

    for split in ("train", "val", "test"):
        for cls in CLASSES:
            (SPLITS / split / cls).mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for path, label, group in selected:
        split = split_of_group[group]
        dst = SPLITS / split / label / path.name
        if not dst.exists():
            shutil.copy2(path, dst)
        counts[split][label] += 1
        rows.append({"source": group, "label": label, "split": split,
                     "path": str(dst.relative_to(KAGGLE))})
    write_csv(KAGGLE / "labels.csv", rows, ["source", "label", "split", "path"])
    print("Chia theo khối ID:")
    for split in ("train", "val", "test"):
        print(f"  {split}: collision={counts[split]['collision']}, "
              f"normal={counts[split]['normal']}")
    print(f"Manifest: {KAGGLE / 'labels.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
