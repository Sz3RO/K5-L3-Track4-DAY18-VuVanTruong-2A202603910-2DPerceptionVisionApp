"""Đánh giá lại trên test bằng cấu hình đã chốt + xuất ảnh lỗi để phân tích.

Chạy sau khi đã có models/collision.pt, models/config.json và data/features.csv:
    .venv/bin/python src/evaluate.py

Kết quả ghi docs/test-metrics.txt (ghi đè bằng số liệu thật) và
docs/error-analysis.md với tối đa 3 lỗi kèm đường dẫn ảnh.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from common import (
    DATA,
    DOCS,
    ERRORS,
    FEATURES,
    FRAMES,
    event_metrics,
    events_from_probs,
    load_config,
    read_csv,
    standardize,
    write_csv,
)
from train import CollisionNet, load_events, predict


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", default=str(DATA / "features.csv"))
    p.add_argument("--events", default=str(DATA / "events.csv"))
    p.add_argument("--model", default="models/collision.pt")
    p.add_argument("--config", default="models/config.json")
    p.add_argument("--max-errors", type=int, default=3)
    return p.parse_args()


def nearest_frame(rows: list[dict], t: float) -> dict | None:
    if not rows:
        return None
    return min(rows, key=lambda r: abs(float(r["t_sec"]) - t))


def frame_path(row: dict) -> Path | None:
    stem = Path(str(row["video"])).stem
    idx = int(row["frame"])
    p = FRAMES / stem / f"f{idx:05d}.jpg"
    return p if p.exists() else None


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / args.config)
    rows = [r for r in read_csv(args.features) if r.get("split") == "test"]
    if not rows:
        print("Chưa có frame test trong data/features.csv.")
        return 1
    events = load_events(Path(args.events))
    x = np.asarray([[float(r[f]) for f in FEATURES] for r in rows], dtype=np.float32)
    net = CollisionNet()
    net.load_state_dict(torch.load(root / args.model, map_location="cpu"))
    probs = predict(net, standardize(x, cfg))
    times = np.asarray([float(r["t_sec"]) for r in rows], dtype=float)

    preds = events_from_probs(probs, times, int(cfg["n_frames"]),
                              float(cfg["p_threshold"]), float(cfg["cooldown_s"]))
    truth = sorted({float(e) for r in rows for e in events.get(str(r["video"]), [])})
    tol = float(cfg["match_tolerance_s"])
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 1 / 30
    duration = float(times.max() - times.min() + dt)
    met = event_metrics(preds, truth, duration, tol)

    lines = [
        "# Kết quả đo test (chốt mô hình, không chỉnh thêm)",
        "",
        f"Kết quả test: Recall = {met['recall']:.3f}",
        f"Kết quả test: Precision = {met['precision']:.3f}",
        f"Kết quả test: F1 = {met['f1']:.3f}",
        f"Kết quả test: False alarms per minute = {met['false_alarms_per_min']:.3f}",
        "",
        f"- Số clip test: {len(set(r['video'] for r in rows))}",
        f"- Số frame test: {len(rows)}",
        f"- Sự kiện thật: {len(truth)}; cảnh báo: {len(preds)}",
        f"- TP / FP / FN: {int(met['tp'])} / {int(met['fp'])} / {int(met['fn'])}",
        f"- Ngưỡng p={cfg['p_threshold']}, N={cfg['n_frames']}, cooldown={cfg['cooldown_s']}s",
        "- Chia test theo nguồn (clip quay riêng); không dùng test để chọn cấu hình.",
        "",
        "Pred events (s): " + ", ".join(f"{t:.2f}" for t in preds),
        "Truth events (s): " + ", ".join(f"{t:.2f}" for t in truth),
        "",
        "Log train: docs/train-log.csv · Cấu hình: models/config.json",
    ]
    (DOCS / "test-metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_csv(DOCS / "test-predictions.csv",
              [{"video": r["video"], "frame": r["frame"], "t_sec": r["t_sec"],
                "prob": f"{p:.6f}"} for r, p in zip(rows, probs)],
              ["video", "frame", "t_sec", "prob"])

    # Lỗi: cảnh báo giả (FP) và sót sự kiện (FN).
    used = set()
    errors: list[dict] = []
    for t in preds:
        if min((abs(t - g) for g in truth), default=1e9) > tol:
            r = nearest_frame(rows, t)
            errors.append({"kind": "FP (báo giả)", "t": t, "row": r})
    for g in truth:
        if min((abs(p - g) for p in preds), default=1e9) > tol:
            r = nearest_frame(rows, g)
            errors.append({"kind": "FN (sót va chạm)", "t": g, "row": r})

    report = ["# Phân tích lỗi trên test", "",
              f"Tổng: {len(preds)} cảnh báo, {len(truth)} sự kiện thật, "
              f"TP={int(met['tp'])}, FP={int(met['fp'])}, FN={int(met['fn'])}.", ""]
    for i, err in enumerate(errors[:args.max_errors]):
        row = err["row"]
        img = frame_path(row) if row else None
        rel = img.relative_to(root).as_posix() if img else "không có frame trích"
        report.append(f"{i + 1}. **{err['kind']}** tại t={err['t']:.2f}s "
                      f"(clip {row['video'] if row else '?'}). "
                      f"Nguyên nhân cần kiểm: che khuất / vật đi ngang sát nhau / va chạm quá nhanh. Ảnh: `{rel}`")
    if not errors:
        report.append("Không thấy lỗi nào trên tập test hiện tại; cần nêu giới hạn của tập test.")
    (DOCS / "error-analysis.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(lines[:8]))
    print(f"Đã ghi: {DOCS / 'test-metrics.txt'}, {DOCS / 'error-analysis.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
