"""Đánh giá cấu hình temporal đã chốt; ghi số liệu cuối và ảnh lỗi thật."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from common import DOCS, SPLITS, load_config, write_csv
from temporal import StackedFrames, build_temporal_model
from train import frame_metrics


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
    ds = StackedFrames(Path(args.data), "test", int(cfg["img_size"]))
    loader = DataLoader(ds, batch_size=int(cfg["batch"]), shuffle=False, num_workers=2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_temporal_model()
    model.load_state_dict(torch.load(root / args.model, map_location="cpu"))
    model.to(device).eval()

    probs: list[float] = []
    with torch.no_grad():
        for x, _ in loader:
            probs.extend(torch.softmax(model(x.to(device)), dim=1)[:, 1].cpu().numpy().tolist())
    probs = np.asarray(probs)
    labels = np.asarray([y for _, ys in loader for y in ys.numpy()])
    threshold = float(cfg["threshold"])
    met = frame_metrics(probs, labels, 1, threshold)

    lines = [
        "# Kết quả đo test (cấu hình cuối: temporal 3 frame)",
        "",
        f"Kết quả test: Recall = {met['recall']:.3f}",
        f"Kết quả test: Precision = {met['precision']:.3f}",
        f"Kết quả test: F1 = {met['f1']:.3f}",
        f"Kết quả test: Accuracy = {met['accuracy']:.3f}",
        "",
        f"- Số chuỗi 3 frame test: {len(ds)}",
        f"- Ngưỡng chọn trên val: {threshold:.2f}",
        f"- TP / FP / FN / TN: {met['tp']} / {met['fp']} / {met['fn']} / {met['tn']}",
        "- Nguồn: Kaggle mdfahimbinamin/... (Apache 2.0), ảnh gốc BDD100K.",
        "- Log train: docs/train-log.csv · Cấu hình: models/config.json",
    ]
    (DOCS / "test-metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_csv(DOCS / "test-predictions.csv",
              [{"seq": i, "label": int(y), "prob": f"{float(p):.6f}"}
               for i, (y, p) in enumerate(zip(labels, probs))],
              ["seq", "label", "prob"])

    pred = (probs >= threshold).astype(int)
    fn = [(i, "FN (sót va chạm)") for i, (y, p) in enumerate(zip(labels, pred))
          if y == 1 and p == 0]
    fp = [(i, "FP (báo giả)") for i, (y, p) in enumerate(zip(labels, pred))
          if y == 0 and p == 1]
    selected = (fn[:2] + fp[:1])[:args.max_errors]
    out_dir = DOCS / "error-images"
    out_dir.mkdir(parents=True, exist_ok=True)
    note = ["# Phân tích lỗi trên test (cấu hình cuối)", "",
            f"Tổng chuỗi test {len(ds)}; TP={met['tp']}, FP={met['fp']}, "
            f"FN={met['fn']}, TN={met['tn']}.", ""]
    for i, (idx, kind) in enumerate(selected):
        paths, _ = ds.samples[idx]
        mid = paths[1]
        rel = mid.relative_to(Path(args.data)).as_posix()
        tag = "fn" if kind.startswith("FN") else "fp"
        dst = out_dir / f"{tag}_{i + 1:02d}.jpg"
        img = cv2.imread(str(mid))
        if img is not None:
            lower = int(img.shape[0] * 0.6)
            img[lower:, :, :] = cv2.GaussianBlur(img[lower:, :, :], (0, 0), 12)
            cv2.imwrite(str(dst), img)
        shown = dst.relative_to(root).as_posix() if dst.exists() else rel
        note.append(f"{i + 1}. **{kind}** ở chuỗi {idx}, ảnh giữa `{rel}` "
                    f"(bản làm mờ: `{shown}`). "
                    "Nguyên nhân cần kiểm: ban đêm/tối, che khuất, hoặc va chạm chỉ rõ "
                    "qua chuyển động giữa các frame.")
    if not selected:
        note.append("Không có lỗi trên tập test hiện tại; cần nêu giới hạn tập test.")
    (DOCS / "error-analysis.md").write_text("\n".join(note) + "\n", encoding="utf-8")
    print("\n".join(lines[:8]))
    print("Đã cập nhật docs/test-metrics.txt và docs/error-analysis.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
