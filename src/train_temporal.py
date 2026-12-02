"""Huấn luyện cấu hình temporal (3 frame liên tiếp), chọn ngưỡng trên val.

Chạy:
    .venv/bin/python src/train_temporal.py --epochs 6 --recall-target 0.90
    .venv/bin/python src/train_temporal.py --epochs 6 --recall-target 0.90 --final
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from common import DOCS, MODELS, SPLITS, load_config, write_csv
from temporal import StackedFrames, build_temporal_model
from train import frame_metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=str(SPLITS))
    p.add_argument("--model-out", default=str(MODELS / "collision-temporal.pt"))
    p.add_argument("--config-out", default=str(MODELS / "config-temporal.json"))
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--recall-target", type=float, default=0.90)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--final", action="store_true")
    return p.parse_args()


def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    probs: list[float] = []
    with torch.no_grad():
        for x, _ in loader:
            logits = model(x.to(device))
            probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy().tolist())
    return np.asarray(probs)


def labels_of(loader: DataLoader) -> np.ndarray:
    return np.asarray([y for _, ys in loader for y in ys.numpy()])


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    import random
    random.seed(args.seed)

    root = Path(args.data)
    train_ds = StackedFrames(root, "train", args.img_size, augment=True)
    val_ds = StackedFrames(root, "val", args.img_size)
    print(f"Chuỗi train={len(train_ds)}, val={len(val_ds)}")
    if not len(train_ds) or not len(val_ds):
        return 1
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_temporal_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    logs: list[dict] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += float(loss) * len(y)
            seen += len(y)
        probs = predict(model, val_loader, device)
        met = frame_metrics(probs, labels_of(val_loader), 1, 0.5)
        logs.append({"epoch": epoch, "train_loss": f"{total / max(seen, 1):.5f}",
                     "val_acc": f"{met['accuracy']:.4f}", "val_f1": f"{met['f1']:.4f}"})
        print(f"epoch {epoch}/{args.epochs} loss={total / max(seen, 1):.4f} "
              f"val_acc={met['accuracy']:.3f} val_f1={met['f1']:.3f}", flush=True)
    write_csv(DOCS / "train-log-temporal.csv", logs,
              ["epoch", "train_loss", "val_acc", "val_f1"])

    val_probs = predict(model, val_loader, device)
    val_labels = labels_of(val_loader)
    best = None
    for thr in np.arange(0.20, 0.81, 0.05):
        met = frame_metrics(val_probs, val_labels, 1, float(thr))
        key = (met["recall"] >= args.recall_target, met["f1"], met["accuracy"])
        if best is None or key > best[0]:
            best = (key, float(thr), met)
    threshold = best[1]
    cfg = load_config(args.config_out)
    cfg.update({"model": "mobilenet_v3_small_temporal", "stack": 3,
                "img_size": args.img_size, "batch": args.batch,
                "collision_idx": 1, "classes": ["normal", "collision"],
                "threshold": threshold, "recall_target": args.recall_target,
                "val_metrics": {k: round(v, 4) for k, v in best[2].items()}})
    Path(args.config_out).write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    torch.save(model.state_dict(), args.model_out)
    print(f"Đã lưu {args.model_out}; ngưỡng chọn trên val = {threshold:.2f}")
    print("Val metrics:", best[2])

    if not args.final:
        print("Chưa đo test. Chạy với --final khi hài lòng.")
        return 0

    test_ds = StackedFrames(root, "test", args.img_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False, num_workers=2)
    probs = predict(model, test_loader, device)
    met = frame_metrics(probs, labels_of(test_loader), 1, threshold)
    lines = [
        "# Kết quả test — cấu hình temporal (đã chốt trên val)",
        "",
        f"Kết quả test: Recall = {met['recall']:.3f}",
        f"Kết quả test: Precision = {met['precision']:.3f}",
        f"Kết quả test: F1 = {met['f1']:.3f}",
        f"Kết quả test: Accuracy = {met['accuracy']:.3f}",
        "",
        f"- Số chuỗi 3 frame test: {len(test_ds)}",
        f"- Ngưỡng chọn trên val: {threshold:.2f} (recall mục tiêu {args.recall_target})",
        f"- TP / FP / FN / TN: {met['tp']} / {met['fp']} / {met['fn']} / {met['tn']}",
        "- Log train: docs/train-log-temporal.csv · Cấu hình: models/config-temporal.json",
    ]
    (DOCS / "test-metrics-temporal.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_csv(DOCS / "test-predictions-temporal.csv",
              [{"seq": i, "label": int(y), "prob": f"{float(p):.6f}"}
               for i, (y, p) in enumerate(zip(labels_of(test_loader), probs))],
              ["seq", "label", "prob"])
    print("\n".join(lines[:8]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
