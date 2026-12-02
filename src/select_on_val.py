"""So sánh ba cấu hình theo TỪNG ẢNH trên val, chọn cấu hình và ngưỡng cuối.

Không đọc tập test. Ghi bảng so sánh vào docs/val-selection.txt và ghi ngưỡng đã chọn
vào models/config.json (khóa `threshold`, đơn vị `eval_unit = image`).

Chạy:
    .venv/bin/python src/select_on_val.py --recall-target 0.85
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from common import DOCS, MODELS, SPLITS, load_config
from per_image import list_split, load_model, pick_threshold, predict_images

CANDIDATES = [
    # tên, loại model, weights, config chứa collision_idx/img_size
    ("config1 · MobileNetV3 một ảnh (tối đa F1)", "single",
     MODELS / "versions/collision-config1.pt", MODELS / "versions/config-config1.json"),
    ("config2 · MobileNetV3 một ảnh (ưu recall)", "single",
     MODELS / "versions/collision-config2.pt", MODELS / "versions/config-config2.json"),
    ("config3 · backbone chung, train trên bộ 3 ảnh", "temporal",
     MODELS / "collision.pt", MODELS / "config.json"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=str(SPLITS))
    p.add_argument("--recall-target", type=float, default=0.85,
                   help="Mục tiêu recall ghi ở mục 1 của REPORT")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items = list_split(Path(args.data), "val")
    if not items:
        print("Thiếu ảnh val. Chạy src/prepare_data.py trước.")
        return 1
    paths = [p for p, _ in items]
    labels = np.asarray([y for _, y in items])

    rows = []
    strict = []  # đối chiếu với tiêu chí recall 0.90 của bản trước
    for name, kind, weights, cfg_path in CANDIDATES:
        cfg = load_config(cfg_path)
        cidx = int(cfg.get("collision_idx", cfg["classes"].index("collision")))
        model = load_model(kind, weights, device)
        probs = predict_images(model, kind, paths, int(cfg["img_size"]), cidx, device)
        thr, met = pick_threshold(probs, labels, args.recall_target)
        rows.append((name, kind, weights, thr, met))
        strict.append((name, *pick_threshold(probs, labels, 0.90)))
        print(f"{name}: ngưỡng {thr:.2f} recall={met['recall']:.3f} "
              f"precision={met['precision']:.3f} f1={met['f1']:.3f}")

    # Chọn: đạt recall mục tiêu trước, rồi F1 cao nhất. Chỉ dùng số val.
    best = max(rows, key=lambda r: (r[4]["recall"] >= args.recall_target, r[4]["f1"]))
    lines = [f"# Chọn cấu hình trên val, đo theo từng ảnh ({len(items)} ảnh val)", "",
             f"Tiêu chí: recall val >= {args.recall_target} rồi tối đa F1. Không dùng test.", "",
             "| Cấu hình | Ngưỡng | Recall | Precision | F1 | Accuracy |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, _, _, thr, m in rows:
        lines.append(f"| {name} | {thr:.2f} | {m['recall']:.3f} | {m['precision']:.3f} "
                     f"| {m['f1']:.3f} | {m['accuracy']:.3f} |")
    lines += ["", f"Chọn: {best[0]} với ngưỡng {best[3]:.2f}."]
    lines += ["", "## Đối chiếu: nếu giữ tiêu chí recall val >= 0.90 của bản trước", "",
              "| Cấu hình | Ngưỡng | Recall | Precision | F1 | Đạt 0.90 |",
              "|---|---:|---:|---:|---:|---|"]
    for name, thr, m in strict:
        lines.append(f"| {name} | {thr:.2f} | {m['recall']:.3f} | {m['precision']:.3f} "
                     f"| {m['f1']:.3f} | {'có' if m['recall'] >= 0.90 else 'không'} |")
    alt = max(strict, key=lambda r: (r[2]["recall"] >= 0.90, r[2]["f1"]))
    lines += ["", f"Với tiêu chí 0.90 sẽ chọn: {alt[0]} với ngưỡng {alt[1]:.2f}."]
    (DOCS / "val-selection.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    final_model = MODELS / "collision.pt"
    if Path(best[2]).resolve() != final_model.resolve():
        shutil.copy2(best[2], final_model)
    cfg = load_config(MODELS / "config.json")
    if best[1] == "single":
        cfg = load_config(CANDIDATES[[r[0] for r in rows].index(best[0])][3])
    cfg.update({"model": "mobilenet_v3_small_temporal" if best[1] == "temporal" else "mobilenet_v3_small",
                "model_kind": best[1], "eval_unit": "image",
                "threshold": best[3], "recall_target": args.recall_target,
                "val_metrics": {k: (int(v) if k in ("tp", "fp", "fn", "tn") else round(float(v), 4)) for k, v in best[4].items()}})
    (MODELS / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False),
                                        encoding="utf-8")
    print("\n".join(lines[-1:]))
    print("Đã ghi docs/val-selection.txt và models/config.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
