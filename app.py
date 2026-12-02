"""Gradio demo công khai cho mô hình phân loại va chạm.

Chạy local:
    .venv/bin/python app.py

Trên Hugging Face Spaces: dùng chính repo này, entrypoint là `app.py`.
Không dùng API secret trong code. Trọng số nằm ở models/collision.pt.
"""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image

from common import load_config
from per_image import load_model, to_tensor

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CFG = load_config(ROOT / "models/config.json")
MODEL = load_model(CFG.get("model_kind", "temporal"),
                   ROOT / "models/collision.pt", DEVICE)
THRESHOLD = float(CFG["threshold"])
N_FRAMES = int(CFG.get("n_frames", 3))
SIZE = int(CFG["img_size"])
CIDX = int(CFG.get("collision_idx", 1))


def probability(rgb: np.ndarray) -> float:
    x = to_tensor(Image.fromarray(rgb), SIZE)
    if CFG.get("model_kind", "temporal") == "temporal":
        x = x.repeat(3, 1, 1)
    with torch.no_grad():
        return float(torch.softmax(MODEL(x[None].to(DEVICE)), dim=1)[0, CIDX])


def blur_plate_region(bgr: np.ndarray) -> np.ndarray:
    """Làm mờ tối thiểu vùng dưới (biển số/nắp capo) trước khi hiển thị."""
    out = bgr.copy()
    lower = int(out.shape[0] * 0.75)
    out[lower:, :, :] = cv2.GaussianBlur(out[lower:, :, :], (0, 0), 10)
    return out


def predict_image(rgb: np.ndarray):
    if rgb is None:
        return None, "Hãy tải ảnh lên.", ""
    p = probability(rgb)
    view = cv2.cvtColor(blur_plate_region(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)),
                        cv2.COLOR_BGR2RGB)
    verdict = "COLLISION - nguy cơ va chạm" if p >= THRESHOLD else "Bình thường"
    return view, f"xác suất = {p:.3f} (ngưỡng {THRESHOLD:.2f})", verdict


def predict_video(video_path: str):
    if not video_path:
        return None, "Hãy tải video lên."
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 360
    out_path = str(Path(ROOT / "docs/demo/web_output.mp4"))
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    recent: deque[bool] = deque(maxlen=N_FRAMES)
    alerts: list[float] = []
    idx = 0
    last_alert = -1e9
    while True:
        ok, frame = cap.read()
        if not ok or idx >= 600:
            break
        t = idx / fps
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        p = probability(rgb)
        recent.append(p >= THRESHOLD)
        is_alert = (len(recent) == N_FRAMES and all(recent)
                    and (t - last_alert) >= float(CFG.get("cooldown_s", 0.8)))
        if is_alert:
            alerts.append(t)
            last_alert = t
        view = blur_plate_region(frame)
        text = "COLLISION!" if is_alert else f"p={p:.2f}"
        cv2.putText(view, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 0, 255) if is_alert else (255, 255, 0), 3)
        writer.write(view)
        idx += 1
    cap.release()
    writer.release()
    summary = (f"Đã xử lý {idx} frame. Cảnh báo: {len(alerts)} lần "
               f"tại {[round(t, 1) for t in alerts[:10]]}" +
               (" ..." if len(alerts) > 10 else ""))
    return out_path, summary


with gr.Blocks(title="Cảnh báo va chạm dashcam") as demo:
    gr.Markdown(
        "# Cảnh báo va chạm từ ảnh dashcam\n\n"
        "Mô hình phân loại ảnh theo nhãn sự kiện của BDD100K (Kaggle, Apache 2.0). "
        "Cảnh báo chỉ bật sau 3 frame liên tiếp vượt ngưỡng. "
        "Đây là bản demo; số liệu thật xem trong REPORT.md."
    )
    with gr.Tab("Ảnh"):
        image_in = gr.Image(type="numpy", label="Ảnh dashcam")
        image_out = gr.Image(type="numpy", label="Ảnh sau khi làm mờ biển số")
        prob_out = gr.Textbox(label="Xác suất")
        verdict_out = gr.Textbox(label="Kết luận")
        gr.Button("Dự đoán").click(predict_image, [image_in],
                                    [image_out, prob_out, verdict_out])
        gr.Examples(["docs/demo/alert_01.jpg", "docs/demo/alert_05.jpg"], image_in)

    with gr.Tab("Video"):
        video_in = gr.Video(label="Video ngắn (tối đa 600 frame)")
        video_out = gr.Video(label="Video đã chú thích")
        video_summary = gr.Textbox(label="Tóm tắt cảnh báo")
        gr.Button("Chạy").click(predict_video, [video_in], [video_out, video_summary])


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
