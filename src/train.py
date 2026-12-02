"""Train bộ phân loại va chạm trên dữ liệu tự quay, chọn cấu hình trên val.

Quy trình đúng quy định:
- fit scaler CHỈ trên train;
- chọn ngưỡng p_threshold, N frame, cooldown CHỈ trên val;
- chạy lượt test DUY NHẤT khi truyền --final, ghi docs/test-metrics.txt.

Chạy:
    .venv/bin/python src/train.py                 # thử nghiệm, chỉ đánh giá val
    .venv/bin/python src/train.py --final         # chốt cấu hình, đo test 1 lần
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import (
    DATA,
    DOCS,
    FEATURES,
    MODELS,
    event_metrics,
    events_from_probs,
    ensure_dirs,
    load_config,
    read_csv,
    save_config,
    standardize,
    write_csv,
)


class CollisionNet(nn.Module):
    def __init__(self, n_features: int = len(FEATURES)) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 16), nn.ReLU(),
            nn.Linear(16, 16), nn.ReLU(),
            nn.Linear(16, 1), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", default=str(DATA / "features.csv"))
    p.add_argument("--events", default=str(DATA / "events.csv"))
    p.add_argument("--out-model", default=str(MODELS / "collision.pt"))
    p.add_argument("--out-config", default=str(MODELS / "config.json"))
    p.add_argument("--epochs", type=int, default=250)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pos-window", type=float, default=0.60)
    p.add_argument("--neg-margin", type=float, default=1.00)
    p.add_argument("--match-tol", type=float, default=0.5)
    p.add_argument("--cooldown", type=float, default=0.8)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--det-conf", type=float, default=0.25)
    p.add_argument("--classes", type=int, nargs="+", default=[2, 5, 7, 32, 39, 41])
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--final", action="store_true",
                   help="Chỉ dùng khi đã chốt cấu hình: đo test một lần.")
    return p.parse_args()


def load_events(path: Path) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for row in read_csv(path):
        if str(row.get("event_type", "collision")).strip().lower() not in {"collision", ""}:
            continue
        out.setdefault(str(row["video"]), []).append(float(row["event_t_sec"]))
    for times in out.values():
        times.sort()
    return out


def build_labels(rows: list[dict], events: dict[str, list[float]],
                 pos_w: float, neg_m: float) -> tuple[list[dict], np.ndarray]:
    keep: list[dict] = []
    labels: list[float] = []
    for row in rows:
        t = float(row["t_sec"])
        evs = events.get(str(row["video"]), [])
        dist = min((abs(t - e) for e in evs), default=1e9)
        if dist <= pos_w:
            keep.append(row)
            labels.append(1.0)
        elif dist > neg_m:
            keep.append(row)
            labels.append(0.0)
    return keep, np.asarray(labels, dtype=np.float32)


def split_arrays(rows: list[dict], labels: np.ndarray, split: str):
    idx = [i for i, r in enumerate(rows) if r.get("split") == split]
    if not idx:
        return [], np.zeros((0, len(FEATURES)), dtype=np.float32), np.zeros(0, dtype=np.float32)
    x = np.asarray([[float(r[f]) for f in FEATURES] for r in rows], dtype=np.float32)
    return [rows[i] for i in idx], x[idx], labels[idx]


def to_matrix(rows: list[dict]) -> np.ndarray:
    return np.asarray([[float(r[f]) for f in FEATURES] for r in rows], dtype=np.float32)


def predict(model: nn.Module, x: np.ndarray) -> np.ndarray:
    if len(x) == 0:
        return np.zeros(0, dtype=float)
    model.eval()
    with torch.no_grad():
        out = model(torch.from_numpy(x))
    return out.cpu().numpy().astype(float)


def evaluate_split(rows: list[dict], probs: np.ndarray, events: dict[str, list[float]],
                   cfg: dict, tol: float) -> tuple[dict[str, float], list[float]]:
    times = np.asarray([float(r["t_sec"]) for r in rows], dtype=float)
    preds = events_from_probs(probs, times, int(cfg["n_frames"]),
                              float(cfg["p_threshold"]), float(cfg["cooldown_s"]))
    truth = [e for r in rows for e in events.get(str(r["video"]), [])]
    truth = sorted(set(round(t, 3) for t in truth))
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 1.0 / 30.0
    duration = float(times.max() - times.min() + dt) if len(times) else 1.0
    metrics = event_metrics(preds, truth, duration, tol)
    return metrics, preds


def main() -> int:
    args = parse_args()
    ensure_dirs()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    rows_all = read_csv(Path(args.features))
    if not rows_all:
        print(f"Chưa có {args.features}. Chạy src/features.py sau khi copy clip vào data/videos/.")
        return 1
    events = load_events(Path(args.events))
    if not events:
        print(f"Chưa có nhãn sự kiện trong {args.events}. Hãy xem clip và ghi mốc va chạm bằng tay.")
        return 1

    labeled, y = build_labels(rows_all, events, args.pos_window, args.neg_margin)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    print(f"Frame có nhãn: {len(labeled)} (dương={n_pos}, âm={n_neg})")
    if n_pos == 0 or n_neg == 0:
        print("Cần ít nhất một frame dương và một frame âm để train.")
        return 1

    tr_rows, x_tr_raw, y_tr = split_arrays(labeled, y, "train")
    va_rows, x_va_raw, y_va = split_arrays(labeled, y, "val")
    te_rows, x_te_raw, _ = split_arrays(labeled, y, "test")
    if len(tr_rows) == 0 or len(va_rows) == 0:
        print("Cần clip train_* và val_* (xem docs/data_collection.md).")
        return 1
    if args.final and len(te_rows) == 0:
        print("Chế độ --final cần clip test_* và nhãn sự kiện tương ứng.")
        return 1

    x_tr = to_matrix(tr_rows)
    mean = x_tr.mean(axis=0)
    std = x_tr.std(axis=0)

    def norm(x: np.ndarray) -> np.ndarray:
        return (x - mean) / np.where(std < 1e-6, 1.0, std)

    x_tr_n, x_va_n, x_te_n = norm(x_tr), norm(x_va_raw), norm(x_te_raw)

    model = CollisionNet()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.BCELoss()
    loader = DataLoader(TensorDataset(torch.from_numpy(x_tr_n), torch.from_numpy(y_tr)),
                        batch_size=args.batch, shuffle=True)
    logs: list[dict] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += float(loss) * len(xb)
        if epoch % 10 == 0 or epoch == 1:
            va_prob = predict(model, x_va_n)
            va_acc = float(((va_prob >= 0.5).astype(float) == y_va).mean()) if len(va_rows) else 0.0
            logs.append({"epoch": epoch, "train_loss": f"{total / len(x_tr):.6f}",
                         "val_frame_acc(note)": f"{va_acc:.4f}"})
    write_csv(DOCS / "train-log.csv", logs, ["epoch", "train_loss", "val_frame_acc(note)"])

    # Chọn cấu hình CHỈ trên val.
    va_prob = predict(model, x_va_n)
    cfg = load_config(args.out_config)
    cfg.update({
        "pos_window_s": args.pos_window,
        "neg_margin_s": args.neg_margin,
        "match_tolerance_s": args.match_tol,
        "cooldown_s": args.cooldown,
        "imgsz": args.imgsz,
        "det_conf": args.det_conf,
        "classes": args.classes,
        "device": args.device,
        "scaler_mean": [float(v) for v in mean],
        "scaler_std": [float(v) for v in std],
    })
    best_key = None
    for thr in np.arange(0.30, 0.81, 0.10):
        for n_frames in (2, 3, 4, 5):
            cfg["p_threshold"] = float(round(thr, 2))
            cfg["n_frames"] = int(n_frames)
            met, _ = evaluate_split(va_rows, va_prob, events, cfg, args.match_tol)
            # Ưu recall, rồi F1, ít báo giả hơn, cuối cùng chọn N nhỏ hơn
            # để không cần cửa sổ xác suất cao quá dài.
            key = (met["recall"] >= 0.80, met["f1"],
                   -met["false_alarms_per_min"], -n_frames)
            if best_key is None or key > best_key:
                best_key = key
                best_val_metrics = {k: round(v, 4) for k, v in met.items()}
    cfg["val_metrics"] = best_val_metrics
    save_config(cfg, Path(args.out_config))
    torch.save(model.state_dict(), Path(args.out_model))
    print(f"Đã lưu model: {args.out_model}")
    print(f"Đã lưu cấu hình (chọn trên val): {args.out_config}")
    print("Val metrics:", best_val_metrics)
    print("Cấu hình chọn: p_threshold =", cfg["p_threshold"],
          "| N =", cfg["n_frames"], "| cooldown =", cfg["cooldown_s"])

    if not args.final:
        print("Chưa đo test. Khi hài lòng với cấu hình, chạy lại với --final.")
        return 0

    # Lượt đo test DUY NHẮT.
    te_prob = predict(model, x_te_n)
    met, pred_events = evaluate_split(te_rows, te_prob, events, cfg, args.match_tol)
    truth_events = sorted({float(e) for r in te_rows for e in events.get(str(r["video"]), [])})
    lines = [
        "# Kết quả đo test (chốt mô hình, không chỉnh thêm)",
        "",
        f"Kết quả test: Recall = {met['recall']:.3f}",
        f"Kết quả test: Precision = {met['precision']:.3f}",
        f"Kết quả test: F1 = {met['f1']:.3f}",
        f"Kết quả test: False alarms per minute = {met['false_alarms_per_min']:.3f}",
        "",
        f"- Số clip test: {len(set(r['video'] for r in te_rows))}",
        f"- Số frame test: {len(te_rows)}",
        f"- Sự kiện thật: {len(truth_events)}",
        f"- Cảnh báo dự đoán: {len(pred_events)}",
        f"- TP / FP / FN: {int(met['tp'])} / {int(met['fp'])} / {int(met['fn'])}",
        f"- Ngưỡng xác suất: {cfg['p_threshold']}, N frame liên tiếp: {cfg['n_frames']}, "
        f"cooldown: {cfg['cooldown_s']}s",
        "- Cấu hình được chọn trên val trước khi đo test.",
        "",
        "Pred events (s): " + ", ".join(f"{t:.2f}" for t in pred_events),
        "Truth events (s): " + ", ".join(f"{t:.2f}" for t in truth_events),
        "",
        "Log train: docs/train-log.csv · Cấu hình: models/config.json",
    ]
    (DOCS / "test-metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_csv(DOCS / "test-predictions.csv",
              [{"video": r["video"], "frame": r["frame"], "t_sec": r["t_sec"],
                "prob": f"{p:.6f}"} for r, p in zip(te_rows, te_prob)],
              ["video", "frame", "t_sec", "prob"])
    print("\n".join(lines[:8]))
    print(f"Đã ghi {DOCS / 'test-metrics.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
