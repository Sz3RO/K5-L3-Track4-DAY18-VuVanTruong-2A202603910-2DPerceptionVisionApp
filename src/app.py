"""App cảnh báo va chạm: webcam/video/thư mục ảnh → xác suất → cảnh báo sau N frame.

- Webcam hoặc video: giữ 3 frame gần nhất làm đầu vào cho model 3 frame.
- Thư mục ảnh (dataset): các ảnh là cảnh độc lập, nên mỗi ảnh được đưa vào model
  riêng (lặp 3 lần, đúng cách đo ở REPORT) và được giữ `--hold` frame để mô phỏng
  một đoạn clip ngắn; app hiện nhãn thật lấy từ tên thư mục để thấy đúng/sai.
- Trước khi lưu demo, biển số, người và nắp capo được làm mờ (src/privacy.py).

Chạy:
    .venv/bin/python src/app.py --source 0                 # webcam
    .venv/bin/python src/app.py --source duong/dan/video.mp4 --save --no-show
    .venv/bin/python src/app.py --image-dir data/kaggle/splits/test --max-images 40 --save --no-show
"""
from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from common import DEMO, ensure_dirs, load_config, write_csv
from per_image import load_model, to_tensor

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default="0", help="0 = webcam, hoặc đường dẫn video")
    p.add_argument("--image-dir", default=None, help="Thư mục ảnh (có thể có collision/, normal/)")
    p.add_argument("--max-images", type=int, default=0, help="Giới hạn số ảnh khi dùng --image-dir")
    p.add_argument("--hold", type=int, default=4, help="Số frame giữ mỗi ảnh khi dùng --image-dir")
    p.add_argument("--fps", type=float, default=5.0, help="FPS khi dùng --image-dir")
    p.add_argument("--model", default="models/collision.pt")
    p.add_argument("--config", default="models/config.json")
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--save", action="store_true", help="Lưu docs/demo/app-output.mp4 (đã làm mờ)")
    p.add_argument("--save-width", type=int, default=640)
    p.add_argument("--max-frames", type=int, default=0)
    return p.parse_args()


def image_stream(args):
    """Sinh (frame BGR, tên ảnh, nhãn thật) theo thứ tự ID, xen kẽ hai lớp."""
    folder = ROOT / args.image_dir
    paths = [p for p in folder.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    paths.sort(key=lambda p: (int(p.stem) if p.stem.isdigit() else 0, p.name))
    if args.max_images:
        paths = paths[:args.max_images]
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        gt = p.parent.name if p.parent.name in ("collision", "normal") else ""
        for _ in range(args.hold):
            yield img, p.name, gt


def video_stream(args):
    source = int(args.source) if args.source.isdigit() else str(ROOT / args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Không mở được nguồn: {args.source}")
        return None, 0.0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    def gen():
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame, "", ""
        finally:
            cap.release()

    return gen(), fps


def to_h264(path: Path) -> None:
    """OpenCV ghi codec mp4v mà trình duyệt/GitHub không phát được; chuyển sang H.264."""
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        print("Không có ffmpeg: video giữ codec mp4v, có thể không xem được trên trình duyệt.")
        return
    tmp = path.with_suffix(".h264.mp4")
    res = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-c:v", "libx264",
                          "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart",
                          str(tmp)])
    if res.returncode == 0:
        tmp.replace(path)


def main() -> int:
    args = parse_args()
    ensure_dirs()
    cfg = load_config(ROOT / args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kind = cfg.get("model_kind", "temporal")
    model = load_model(kind, ROOT / args.model, device)
    cidx = int(cfg.get("collision_idx", 1))
    size = int(cfg["img_size"])
    threshold = float(cfg["threshold"])
    n_frames = int(cfg["n_frames"])
    cooldown = float(cfg["cooldown_s"])

    if args.image_dir:
        frames, fps = image_stream(args), args.fps
    else:
        frames, fps = video_stream(args)
        if frames is None:
            return 1

    anonymize = None
    if args.save:
        from privacy import anonymize

    buffer: deque[torch.Tensor] = deque(maxlen=3)
    recent: deque[bool] = deque(maxlen=n_frames)
    writer = None
    last_alert = -1e9
    prev_name = ""
    events: list[dict] = []
    per_image: dict[str, tuple[str, float, bool]] = {}
    anon_cache: dict[str, np.ndarray] = {}
    idx = 0
    t0 = time.time()

    for frame, name, gt in frames:
        if args.max_frames and idx >= args.max_frames:
            break
        t = idx / fps
        if name != prev_name:
            # Ảnh mới là cảnh độc lập: không mang chuỗi frame và cooldown từ ảnh trước sang.
            recent.clear()
            last_alert = -1e9
            prev_name = name
        x = to_tensor(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), size)
        if kind == "temporal":
            if args.image_dir:
                inp = x.repeat(3, 1, 1)  # ảnh độc lập: đo riêng từng ảnh
            else:
                buffer.append(x)
                while len(buffer) < 3:
                    buffer.append(x)
                inp = torch.cat(list(buffer), dim=0)
        else:
            inp = x
        with torch.no_grad():
            prob = float(torch.softmax(model(inp[None].to(device)), 1)[0, cidx])

        recent.append(prob >= threshold)
        is_alert = len(recent) == n_frames and all(recent) and (t - last_alert) >= cooldown
        if is_alert:
            last_alert = t
            events.append({"t_sec": f"{t:.2f}", "image": name, "gt": gt, "prob": f"{prob:.3f}"})
        if name:
            seen = per_image.get(name, (gt, prob, False))
            per_image[name] = (gt, prob, seen[2] or is_alert)

        if anonymize is not None:
            if name and name in anon_cache:
                view = anon_cache[name].copy()
            else:
                view = anonymize(frame)
                if name:
                    anon_cache = {name: view.copy()}
        else:
            view = frame.copy()
        h, w = view.shape[:2]
        flagged = per_image.get(name, ("", 0, False))[2] if name else is_alert
        color = (0, 0, 255) if flagged else (0, 200, 0)
        cv2.rectangle(view, (0, 0), (w, 56), (0, 0, 0), -1)
        label = f"COLLISION!  p={prob:.2f}" if flagged else f"binh thuong  p={prob:.2f}"
        cv2.putText(view, label, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        if gt:
            ok = flagged == (gt == "collision")
            cv2.putText(view, f"nhan that: {gt}", (w - 420, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (255, 255, 255) if ok else (0, 165, 255), 2)
        cv2.putText(view, f"t={t:.1f}s  {name}  nguong={threshold:.2f}  N={n_frames}",
                    (16, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        if args.save:
            out = cv2.resize(view, (args.save_width, int(h * args.save_width / w)))
            if writer is None:
                writer = cv2.VideoWriter(str(DEMO / "app-output.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (out.shape[1], out.shape[0]))
            writer.write(out)
            if is_alert and len(events) <= 8:
                cv2.imwrite(str(DEMO / f"alert_{len(events) - 1:02d}.jpg"), out)
        if not args.no_show:
            cv2.imshow("Collision app", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        idx += 1

    if writer is not None:
        writer.release()
        to_h264(DEMO / "app-output.mp4")
        write_csv(DEMO / "events.csv", events, ["t_sec", "image", "gt", "prob"])
        print(f"Đã lưu {DEMO / 'app-output.mp4'} và {DEMO / 'events.csv'}")
    if not args.no_show:
        cv2.destroyAllWindows()
    elapsed = max(time.time() - t0, 1e-6)
    print(f"Xử lý {idx} frame trong {elapsed:.1f}s (~{idx / elapsed:.1f} FPS), {len(events)} cảnh báo")
    labeled = [v for v in per_image.values() if v[0]]
    if labeled:
        tp = sum(1 for g, _, a in labeled if g == "collision" and a)
        fp = sum(1 for g, _, a in labeled if g == "normal" and a)
        fn = sum(1 for g, _, a in labeled if g == "collision" and not a)
        tn = sum(1 for g, _, a in labeled if g == "normal" and not a)
        print(f"Theo ảnh trong demo: TP={tp} FP={fp} FN={fn} TN={tn}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
