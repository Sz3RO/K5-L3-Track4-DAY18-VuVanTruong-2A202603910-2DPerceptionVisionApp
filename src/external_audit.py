"""Đánh giá model ĐÃ CHỐT trên tập ngoài chưa từng thấy.

Không train, không chọn ngưỡng, không đổi model. Chỉ đo một lượt.

Nguồn dương: Kaggle `nearcliff/ccd-short` (MIT), 1500 ảnh crash frame.
Nguồn âm: ảnh `n` trong BDD100K/Kaggle Apache 2.0 KHÔNG nằm trong labels.csv
(tức chưa từng được dùng train/val/test).

Ghi docs/external-audit.txt.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import DOCS, KAGGLE, load_config
from per_image import load_model, predict_images

ROOT = Path(__file__).resolve().parents[1]
CCD = Path("/tmp/opencode/kaggle/ccd/train_images")


def main() -> int:
    cfg = load_config(ROOT / "models/config.json")
    threshold = float(cfg["threshold"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(cfg.get("model_kind", "temporal"),
                       ROOT / "models/collision.pt", device)
    cidx = int(cfg.get("collision_idx", 1))

    if not CCD.exists():
        print(f"Thiếu {CCD}. Giải nén /tmp/opencode/kaggle/ccd-short.zip trước.")
        return 1
    positives = sorted(CCD.glob("*.jpg"))
    if not positives:
        print("Không thấy ảnh CCD.")
        return 1

    used = {Path(r["path"]).name for r in csv.DictReader((KAGGLE / "labels.csv").open(encoding="utf-8"))}
    xlsx = pd.read_excel(Path("/tmp/opencode/kaggle/dataset_database.xlsx"))
    normal_names = [str(r["subject"]).strip() for _, r in xlsx.iterrows()
                    if str(r["collision"]).strip().lower() == "n"]
    unused_normals = [n for n in normal_names if n not in used]
    random.Random(0).shuffle(unused_normals)
    neg_dir = KAGGLE / "raw/Compressed/dataset"
    negatives = [neg_dir / n for n in unused_normals[:600] if (neg_dir / n).exists()]
    if not negatives:
        print("Không tìm thấy ảnh normal chưa dùng.")
        return 1

    p_pos = predict_images(model, cfg.get("model_kind", "temporal"), positives,
                           int(cfg["img_size"]), cidx, device)
    p_neg = predict_images(model, cfg.get("model_kind", "temporal"), negatives,
                           int(cfg["img_size"]), cidx, device)
    recall = float((p_pos >= threshold).mean())
    fpr = float((p_neg >= threshold).mean())
    tp, fp, fn, tn = int((p_pos >= threshold).sum()), int((p_neg >= threshold).sum()), \
        int((p_pos < threshold).sum()), int((p_neg < threshold).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0

    lines = [
        "# Đánh giá ngoài trên dữ liệu chưa từng thấy",
        "",
        "Model, trọng số và ngưỡng được giữ nguyên từ bản nộp; không train lại, không chọn ngưỡng.",
        f"Ngưỡng lấy từ `models/config.json`: {threshold:.2f} (đã chốt trên val của tập Kaggle ban đầu).",
        "",
        "| Tập | Nguồn | License | Số ảnh | Vai trò |",
        "|---|---|---|---:|---|",
        "| Dương | Kaggle `nearcliff/ccd-short` | MIT | 1500 | crash frame, model chưa từng thấy |",
        "| Âm | Ảnh `n` trong Kaggle BDD100K không nằm trong labels.csv | Apache 2.0 | "
        f"{len(negatives)} | normal frame, model chưa từng thấy |",
        "",
        f"- Recall trên tập dương ngoài: **{recall:.3f}** ({tp}/{tp + fn})",
        f"- False-positive rate trên tập âm ngoài: **{fpr:.3f}** ({fp}/{fp + tn})",
        f"- Nếu gộp hai tập: precision = {precision:.3f}, TP/FP/FN/TN = {tp}/{fp}/{fn}/{tn}",
        "",
        "## Giới hạn",
        "",
        "- Hai nguồn ảnh khác dataset huấn luyện, nên đây là phép kiểm tra chuyển miền, "
        "không phải thay thế con số test trong REPORT.",
        "- `ccd-short` gồm các frame trước sự kiện va chạm, giống bản chất nhãn sự kiện "
        "của BDD100K; vẫn có nhiễu nhãn tương tự.",
        "- Không dùng kết quả này để chỉnh model hay ngưỡng; chỉ báo cáo một lượt.",
        "",
        "Lệnh tái tạo: `.venv/bin/python src/external_audit.py`",
    ]
    (DOCS / "external-audit.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:14]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
