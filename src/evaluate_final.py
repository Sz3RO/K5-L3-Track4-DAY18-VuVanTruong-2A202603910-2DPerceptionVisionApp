"""Đo mô hình đã chốt trên test MỘT lượt; ghi số liệu, khoảng tin cậy và ảnh lỗi.

Mặc định đo theo từng ảnh (`--unit image`), là đơn vị trung thực cho app vì ảnh có ID
liên tiếp phần lớn không cùng video. `--unit seq3` tái tạo con số cũ của cấu hình 3
(bộ 3 ảnh cùng lớp, chồng lấn), chỉ để đối chiếu, ghi vào docs/versions/.

Chạy:
    .venv/bin/python src/evaluate_final.py
    .venv/bin/python src/evaluate_final.py --unit seq3
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from common import DOCS, SPLITS, load_config, write_csv
from per_image import list_split, load_model, predict_images
from temporal import StackedFrames
from train import frame_metrics

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=str(SPLITS))
    p.add_argument("--model", default="models/collision.pt")
    p.add_argument("--config", default="models/config.json")
    p.add_argument("--unit", choices=["image", "seq3"], default="image")
    p.add_argument("--n-errors", type=int, default=2, help="Số FN và số FP lấy ảnh")
    p.add_argument("--no-images", action="store_true", help="Không ghi lại ảnh lỗi")
    return p.parse_args()


def bootstrap_ci(probs: np.ndarray, labels: np.ndarray, thr: float,
                 n: int = 2000, seed: int = 0) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    out: dict[str, list[float]] = {"recall": [], "precision": [], "f1": []}
    for _ in range(n):
        idx = rng.integers(0, len(labels), len(labels))
        m = frame_metrics(probs[idx], labels[idx], 1, thr)
        for k in out:
            out[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
            for k, v in out.items()}


def eval_seq3(args, cfg) -> int:
    ds = StackedFrames(Path(args.data), "test", int(cfg["img_size"]))
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model("temporal", ROOT / args.model, device)
    probs, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            probs += torch.softmax(model(x.to(device)), 1)[:, 1].cpu().numpy().tolist()
            labels += y.numpy().tolist()
    thr = 0.25  # ngưỡng của cấu hình 3 khi chọn theo bộ 3 ảnh trên val
    m = frame_metrics(np.asarray(probs), np.asarray(labels), 1, thr)
    lines = ["# Cấu hình 3 đo theo bộ 3 ảnh cùng lớp (số cũ, chỉ để đối chiếu)", "",
             "CẢNH BÁO: ba ảnh ID liên tiếp phần lớn KHÔNG cùng video và luôn cùng nhãn,",
             "nên con số này cao hơn hiệu năng thật của app trên từng frame.", "",
             f"Recall = {m['recall']:.3f} · Precision = {m['precision']:.3f} · "
             f"F1 = {m['f1']:.3f} · Accuracy = {m['accuracy']:.3f}",
             f"- Số bộ test (chồng lấn): {len(ds)} · ngưỡng {thr}",
             f"- TP / FP / FN / TN: {m['tp']} / {m['fp']} / {m['fn']} / {m['tn']}"]
    (DOCS / "versions/test-metrics-config3-seq3.txt").write_text("\n".join(lines) + "\n",
                                                                  encoding="utf-8")
    print("\n".join(lines))
    return 0


def save_error_image(path: Path, dst: Path, caption: str) -> None:
    from privacy import anonymize
    img = cv2.imread(str(path))
    img = anonymize(img)
    cv2.rectangle(img, (0, 0), (img.shape[1], 44), (0, 0, 0), -1)
    cv2.putText(img, caption, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imwrite(str(dst), img)


def main() -> int:
    args = parse_args()
    cfg = load_config(ROOT / args.config)
    if args.unit == "seq3":
        return eval_seq3(args, cfg)

    items = list_split(Path(args.data), "test")
    paths = [p for p, _ in items]
    labels = np.asarray([y for _, y in items])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kind = cfg.get("model_kind", "temporal")
    cidx = int(cfg.get("collision_idx", 1))
    model = load_model(kind, ROOT / args.model, device)
    probs = predict_images(model, kind, paths, int(cfg["img_size"]), cidx, device)
    thr = float(cfg["threshold"])
    met = frame_metrics(probs, labels, 1, thr)
    ci = bootstrap_ci(probs, labels, thr)

    # Phân tích theo độ sáng: ảnh tối (đêm) so với ảnh sáng.
    bright = np.asarray([float(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).mean()) for p in paths])
    dark = bright < 70
    by_light = {name: frame_metrics(probs[mask], labels[mask], 1, thr)
                for name, mask in (("tối (độ sáng TB < 70)", dark), ("sáng", ~dark))}

    lines = [
        "# Kết quả đo test (cấu hình cuối, đo theo từng ảnh)",
        "",
        f"Kết quả test: Recall = {met['recall']:.3f}",
        f"Kết quả test: Precision = {met['precision']:.3f}",
        f"Kết quả test: F1 = {met['f1']:.3f}",
        f"Kết quả test: Accuracy = {met['accuracy']:.3f}",
        "",
        f"- Số ảnh test: {len(items)} (collision={int(labels.sum())}, normal={int((labels == 0).sum())})",
        f"- Mô hình: models/collision.pt ({cfg.get('model')}), ngưỡng chọn trên val: {thr:.2f}",
        f"- TP / FP / FN / TN: {met['tp']} / {met['fp']} / {met['fn']} / {met['tn']}",
        "- Khoảng tin cậy 95% (bootstrap 2000 lần theo ảnh): "
        + ", ".join(f"{k} {lo:.3f}–{hi:.3f}" for k, (lo, hi) in ci.items()),
        "- Theo độ sáng: " + "; ".join(
            f"{name}: n={m['tp'] + m['fp'] + m['fn'] + m['tn']}, recall {m['recall']:.3f}, "
            f"precision {m['precision']:.3f}" for name, m in by_light.items()),
        "- Chọn cấu hình: docs/val-selection.txt · Log train: docs/train-log.csv",
    ]
    (DOCS / "test-metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_csv(DOCS / "test-predictions.csv",
              [{"path": p.relative_to(Path(args.data)).as_posix(), "label": int(y),
                "prob": f"{float(pb):.6f}", "brightness": f"{b:.1f}"}
               for p, y, pb, b in zip(paths, labels, probs, bright)],
              ["path", "label", "prob", "brightness"])

    # Ảnh lỗi: các lỗi "tự tin" nhất, tức xa ngưỡng nhất, để phân tích nguyên nhân.
    fn = sorted([i for i in range(len(labels)) if labels[i] == 1 and probs[i] < thr],
                key=lambda i: probs[i])[:args.n_errors]
    fp = sorted([i for i in range(len(labels)) if labels[i] == 0 and probs[i] >= thr],
                key=lambda i: -probs[i])[:args.n_errors]
    out_dir = DOCS / "error-images"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for tag, idxs in (("fn", fn), ("fp", fp)):
        for k, i in enumerate(idxs, 1):
            name = f"{tag}_{k:02d}.jpg"
            if not args.no_images:
                save_error_image(paths[i], out_dir / name,
                                 f"{tag.upper()}  {paths[i].name}  p={probs[i]:.2f}  thr={thr:.2f}")
            rows.append({"image": f"docs/error-images/{name}", "kind": tag.upper(),
                         "source": paths[i].relative_to(Path(args.data)).as_posix(),
                         "prob": f"{probs[i]:.3f}", "brightness": f"{bright[i]:.1f}"})
    write_csv(DOCS / "error-candidates.csv", rows, ["image", "kind", "source", "prob", "brightness"])
    print("\n".join(lines))
    print("Đã ghi docs/test-metrics.txt, docs/test-predictions.csv, docs/error-candidates.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
