"""Đo lại trên test với cấu hình đã chốt và xuất ảnh lỗi thật."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from common import DOCS, ERRORS, SPLITS, load_config, write_csv
from train import build_model, frame_metrics, make_transforms


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=str(SPLITS))
    p.add_argument("--model", default="models/collision.pt")
    p.add_argument("--config", default="models/config.json")
    p.add_argument("--max-errors", type=int, default=3)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / args.config)
    test_dir = Path(args.data) / "test"
    if not test_dir.exists():
        print("Chưa có thư mục test.")
        return 1

    ds = datasets.ImageFolder(test_dir, make_transforms(int(cfg["img_size"]), False))
    loader = DataLoader(ds, batch_size=int(cfg["batch"]), shuffle=False,
                        num_workers=2, pin_memory=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(len(cfg["classes"]))
    model.load_state_dict(torch.load(root / args.model, map_location="cpu"))
    model.to(device).eval()

    probs: list[float] = []
    with torch.no_grad():
        for images, _ in loader:
            logits = model(images.to(device))
            p = torch.softmax(logits, dim=1)[:, int(cfg["collision_idx"])].cpu().numpy()
            probs.extend(p.tolist())
    probs = np.asarray(probs)
    threshold = float(cfg["threshold"])
    truth = np.asarray([y for _, y in ds.samples])
    met = frame_metrics(probs, truth, int(cfg["collision_idx"]), threshold)

    lines = [
        "# Kết quả đo test (chốt mô hình, không chỉnh thêm)",
        "",
        f"Kết quả test: Recall = {met['recall']:.3f}",
        f"Kết quả test: Precision = {met['precision']:.3f}",
        f"Kết quả test: F1 = {met['f1']:.3f}",
        f"Kết quả test: Accuracy = {met['accuracy']:.3f}",
        "",
        f"- Số ảnh test: {len(ds)}",
        f"- Ngưỡng chọn trên val: {threshold:.2f}",
        f"- TP / FP / FN / TN: {met['tp']} / {met['fp']} / {met['fn']} / {met['tn']}",
        "- Nguồn dữ liệu: Kaggle mdfahimbinamin/... (Apache 2.0), gốc từ BDD100K.",
        "- Log train: docs/train-log.csv · Cấu hình: models/config.json",
    ]
    (DOCS / "test-metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_csv(DOCS / "test-predictions.csv",
              [{"path": str(Path(p).relative_to(Path(args.data))), "label": int(y),
                "prob": f"{float(pb):.6f}"}
               for (p, y), pb in zip(ds.samples, probs)],
              ["path", "label", "prob"])

    pred = (probs >= threshold).astype(int)
    errors: list[tuple[str, Path]] = []
    for (path, y), p, yhat in zip(ds.samples, probs, pred):
        if yhat == 1 and y != cfg["collision_idx"]:
            errors.append(("FP (báo giả)", Path(path)))
        elif yhat == 0 and y == cfg["collision_idx"]:
            errors.append(("FN (sót va chạm)", Path(path)))

    ERRORS.mkdir(parents=True, exist_ok=True)
    out_dir = DOCS / "error-images"
    out_dir.mkdir(parents=True, exist_ok=True)
    note = ["# Phân tích lỗi trên test", "",
            f"Tổng ảnh test {len(ds)}; TP={met['tp']}, FP={met['fp']}, "
            f"FN={met['fn']}, TN={met['tn']}.", ""]
    fn_errors = [e for e in errors if e[0].startswith("FN")]
    fp_errors = [e for e in errors if e[0].startswith("FP")]
    selected = (fn_errors[:2] + fp_errors[:1])[:args.max_errors]
    data_root = Path(args.data)
    for i, (kind, src) in enumerate(selected):
        rel = src.relative_to(data_root).as_posix()
        tag = "fn" if kind.startswith("FN") else "fp"
        dst = out_dir / f"{tag}_{i + 1:02d}.jpg"
        if src.exists():
            img = cv2.imread(str(src))
            if img is not None:
                lower = int(img.shape[0] * 0.6)
                img[lower:, :, :] = cv2.GaussianBlur(img[lower:, :, :], (0, 0), 12)
                cv2.imwrite(str(dst), img)
        shown = dst.relative_to(root).as_posix() if dst.exists() else rel
        note.append(f"{i + 1}. **{kind}**: ảnh gốc `{rel}` (bản đã làm mờ biển số: `{shown}`). "
                    "Nguyên nhân cần kiểm: ảnh chụp ban đêm/tối, vật bị che, hoặc tín hiệu va chạm "
                    "chỉ rõ qua vài frame liên tiếp nên một ảnh tĩnh không thể hiện sự kiện.")
    if not errors:
        note.append("Không có lỗi trên tập test hiện tại; cần nêu giới hạn của tập test.")
    (DOCS / "error-analysis.md").write_text("\n".join(note) + "\n", encoding="utf-8")
    print("\n".join(lines[:8]))
    print(f"Đã ghi {DOCS / 'test-metrics.txt'} và {DOCS / 'error-analysis.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
