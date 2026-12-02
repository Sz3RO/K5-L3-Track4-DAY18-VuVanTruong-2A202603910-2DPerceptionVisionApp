"""Fine-tune MobileNetV3 trên dataset Kaggle va chạm / không va chạm.

- train: học tham số trên tập train đã lọc;
- val: chọn ngưỡng xác suất (KHÔNG đụng vào test);
- test: đo một lần với --final.

Đây là script của cấu hình 1 và 2 (model một ảnh). Đầu ra mặc định ghi vào
models/versions/ và docs/versions/ để không ghi đè cấu hình cuối.

Chạy:
    .venv/bin/python src/train.py --recall-target 0.90   # chỉ đánh giá val
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

from common import DOCS, MODELS, SPLITS, ensure_dirs, load_config, save_config, write_csv

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=str(SPLITS))
    p.add_argument("--model-out", default=str(MODELS / "versions/collision-single.pt"))
    p.add_argument("--config-out", default=str(MODELS / "versions/config-single.json"))
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--recall-target", type=float, default=0.80,
                   help="Recall tối thiểu trên val khi chọn ngưỡng; ưu recall hơn F1.")
    p.add_argument("--final", action="store_true")
    return p.parse_args()


def make_transforms(size: int, train: bool) -> transforms.Compose:
    ops: list = [transforms.Resize((size, size))]
    if train:
        ops += [transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.15, contrast=0.15)]
    ops += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(ops)


def build_model(n_classes: int) -> nn.Module:
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = models.mobilenet_v3_small(weights=weights)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, n_classes)
    return model


def predict(model: nn.Module, loader: DataLoader, device: torch.device,
            collision_idx: int):
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for images, ys in loader:
            images = images.to(device)
            logits = model(images)
            p = torch.softmax(logits, dim=1)[:, collision_idx].cpu().numpy()
            probs.extend(p.tolist())
            labels.extend(ys.numpy().tolist())
    return np.asarray(probs), np.asarray(labels)


def frame_metrics(probs: np.ndarray, labels: np.ndarray, collision_idx: int,
                  threshold: float) -> dict[str, float]:
    pred = (probs >= threshold).astype(int)
    truth = (labels == collision_idx).astype(int)
    tp = int(((pred == 1) & (truth == 1)).sum())
    fp = int(((pred == 1) & (truth == 0)).sum())
    fn = int(((pred == 0) & (truth == 1)).sum())
    tn = int(((pred == 0) & (truth == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1,
            "accuracy": (tp + tn) / max(len(truth), 1)}


def main() -> int:
    args = parse_args()
    ensure_dirs()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    root = Path(args.data)
    train_dir, val_dir, test_dir = root / "train", root / "val", root / "test"
    for d in (train_dir, val_dir):
        if not d.exists():
            print(f"Thiếu {d}. Chạy src/prepare_data.py trước.")
            return 1
    if args.final and not test_dir.exists():
        print("Chế độ --final cần thư mục test.")
        return 1

    size = args.img_size
    train_ds = datasets.ImageFolder(train_dir, make_transforms(size, True))
    val_ds = datasets.ImageFolder(val_dir, make_transforms(size, False))
    class_to_idx = train_ds.class_to_idx
    if set(class_to_idx) != {"collision", "normal"}:
        print("Cần đúng 2 thư mục lớp: collision/ và normal/")
        return 1
    collision_idx = class_to_idx["collision"]

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=2, pin_memory=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(len(class_to_idx)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    log_rows: list[dict] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for images, ys in train_loader:
            images, ys = images.to(device), ys.to(device)
            opt.zero_grad()
            loss = loss_fn(model(images), ys)
            loss.backward()
            opt.step()
            total += float(loss) * len(ys)
            seen += len(ys)
        probs, labels = predict(model, val_loader, device, collision_idx)
        met = frame_metrics(probs, labels, collision_idx, 0.5)
        log_rows.append({"epoch": epoch,
                         "train_loss": f"{total / max(seen, 1):.5f}",
                         "val_acc": f"{met['accuracy']:.4f}",
                         "val_f1": f"{met['f1']:.4f}"})
        print(f"epoch {epoch}/{args.epochs} loss={total / max(seen, 1):.4f} "
              f"val_acc={met['accuracy']:.3f} val_f1={met['f1']:.3f}", flush=True)
    write_csv(DOCS / "versions/train-log-single.csv", log_rows,
              ["epoch", "train_loss", "val_acc", "val_f1"])

    # Chọn ngưỡng CHỈ trên val.
    val_probs, val_labels = predict(model, val_loader, device, collision_idx)
    best = None
    for thr in np.arange(0.20, 0.81, 0.05):
        met = frame_metrics(val_probs, val_labels, collision_idx, float(thr))
        # Cấu hình an toàn: ưu tiên recall dat mục tiêu, sau đó mới tối đa F1.
        key = (met["recall"] >= args.recall_target, met["f1"], met["accuracy"])
        if best is None or key > best[0]:
            best = (key, float(thr), met)
    threshold = best[1]
    cfg = load_config(args.config_out)
    cfg.update({
        "img_size": size, "batch": args.batch, "threshold": threshold,
        "mean": IMAGENET_MEAN, "std": IMAGENET_STD,
        "classes": train_ds.classes, "collision_idx": collision_idx,
        "val_metrics": {k: round(v, 4) for k, v in best[2].items()},
    })
    save_config(cfg, Path(args.config_out))
    torch.save(model.state_dict(), Path(args.model_out))
    print(f"Đã lưu model {args.model_out}; ngưỡng chọn trên val = {threshold:.2f}")
    print("Val metrics:", best[2])

    if not args.final:
        print("Chưa đo test. Chạy lại với --final khi hài lòng.")
        return 0

    test_ds = datasets.ImageFolder(test_dir, make_transforms(size, False))
    test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False,
                             num_workers=2, pin_memory=True)
    probs, labels = predict(model, test_loader, device, collision_idx)
    met = frame_metrics(probs, labels, collision_idx, threshold)
    lines = [
        "# Kết quả đo test (chốt mô hình, không chỉnh thêm)",
        "",
        f"Kết quả test: Recall = {met['recall']:.3f}",
        f"Kết quả test: Precision = {met['precision']:.3f}",
        f"Kết quả test: F1 = {met['f1']:.3f}",
        f"Kết quả test: Accuracy = {met['accuracy']:.3f}",
        "",
        f"- Số ảnh test: {len(test_ds)} (collision={sum(1 for _, y in test_ds.samples if y == collision_idx)}, "
        f"normal={sum(1 for _, y in test_ds.samples if y != collision_idx)})",
        f"- Ngưỡng xác suất chọn trên val: {threshold:.2f}",
        f"- TP / FP / FN / TN: {met['tp']} / {met['fp']} / {met['fn']} / {met['tn']}",
        "- Nguồn: Kaggle mdfahimbinamin/... (Apache 2.0), ảnh gốc từ BDD100K.",
        "- Log train: docs/train-log.csv · Cấu hình: models/config.json",
    ]
    (DOCS / "versions/test-metrics-single.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_csv(DOCS / "versions/test-predictions-single.csv",
              [{"path": str(Path(p).relative_to(root)), "label": int(y),
                "prob": f"{float(pb):.6f}"}
               for (p, y), pb in zip(test_ds.samples, probs)],
              ["path", "label", "prob"])
    print("\n".join(lines[:8]))
    print(f"Đã ghi {DOCS / 'test-metrics.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
