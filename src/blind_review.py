"""Rà nhãn test GIẤU NHÃN trên một mẫu ngẫu nhiên.

Người rà chỉ thấy ảnh, không thấy tên file, nhãn gốc hay dự đoán của model. Mỗi lần bấm
được ghi ngay vào docs/blind-review.csv kèm thời điểm; tắt đi mở lại sẽ làm tiếp.
Script không tự điền câu trả lời. Kết quả không dùng để sửa nhãn hay chọn model.

Chạy:
    .venv/bin/python src/blind_review.py             # mở http://127.0.0.1:7861
    .venv/bin/python src/blind_review.py --summary   # sau khi rà đủ, ghi docs/blind-review.md
"""
from __future__ import annotations

import argparse
import random
from collections import Counter
from datetime import datetime
from pathlib import Path

from PIL import Image

from common import DOCS, KAGGLE, read_csv, write_csv

FIELDS = ["order", "image", "answer", "answered_at"]
ANSWERS = {"Có va chạm": "collision", "Không va chạm": "normal", "Không chắc": "unsure"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=18)
    p.add_argument("--out", default=str(DOCS / "blind-review.csv"))
    p.add_argument("--summary", action="store_true")
    return p.parse_args()


def make_sample(n: int, seed: int) -> list[dict]:
    rows = [r for r in read_csv(KAGGLE / "labels.csv") if r["split"] == "test"]
    rows.sort(key=lambda r: Path(r["path"]).name)
    return random.Random(seed).sample(rows, n)


def record(out: Path, sample: list[dict], i: int, answer: str) -> None:
    """Ghi câu trả lời cho ảnh thứ i; bỏ qua nếu bấm đúp."""
    rows = read_csv(out)
    if i != len(rows) or i >= len(sample):
        return
    rows.append({"order": i + 1, "image": Path(sample[i]["path"]).name, "answer": answer,
                 "answered_at": datetime.now().astimezone().isoformat(timespec="seconds")})
    write_csv(out, rows, FIELDS)


def summarize(out: Path, sample: list[dict]) -> int:
    rows = read_csv(out)
    if len(rows) < len(sample):
        print(f"Mới rà {len(rows)}/{len(sample)} ảnh. Rà đủ rồi mới tổng hợp.")
        return 1
    label = {Path(r["path"]).name: r["label"] for r in sample}
    table = Counter((label[r["image"]], r["answer"]) for r in rows)
    n = len(rows)
    unsure = sum(r["answer"] == "unsure" for r in rows)
    sure = n - unsure
    agree = table["collision", "collision"] + table["normal", "normal"]
    times = [datetime.fromisoformat(r["answered_at"]) for r in rows]
    pace = (times[-1] - times[0]).total_seconds() / max(n - 1, 1)
    lines = ["# Rà nhãn test giấu nhãn trên mẫu ngẫu nhiên", "",
             f"- Mẫu: {n} trên 573 ảnh test, một người rà, từ {rows[0]['answered_at']} "
             f"đến {rows[-1]['answered_at']}.",
             f"- Tốc độ trung bình: {pace:.1f} giây mỗi ảnh.",
             f"- Không chắc: {unsure}/{n} ({unsure / n:.0%}).",
             f"- Khớp nhãn gốc trong các ảnh trả lời chắc chắn: {agree}/{sure}"
             + (f" ({agree / sure:.0%})." if sure else "."), "",
             "| Nhãn gốc | Có va chạm | Không va chạm | Không chắc |", "|---|---:|---:|---:|"]
    for g in ("collision", "normal"):
        lines.append(f"| {g} | " + " | ".join(str(table[g, a]) for a in ANSWERS.values()) + " |")
    lines += ["", "Giới hạn: chỉ là một mẫu, một người rà, xem từ ảnh tĩnh; tốc độ rà ở trên cho biết mức kỹ. Người rà từng xem lướt "
              "contact sheet có in nhãn nên có thể còn nhớ vài ảnh. Nhãn gốc không bị sửa và "
              "số liệu test không thay đổi theo kết quả này."]
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


def main() -> int:
    args = parse_args()
    out = Path(args.out)
    sample = make_sample(args.n, args.seed)
    if args.summary:
        return summarize(out, sample)

    import gradio as gr

    def show():
        i = len(read_csv(out))
        if i >= len(sample):
            return None, "## Xong! Đóng tab rồi chạy lại với `--summary`.", i
        return Image.open(KAGGLE / sample[i]["path"]).convert("RGB"), f"## Ảnh {i + 1}/{len(sample)}", i

    def undo():
        write_csv(out, read_csv(out)[:-1], FIELDS)
        return show()

    with gr.Blocks(title="Rà nhãn giấu nhãn") as ui:
        gr.Markdown("**Trong ảnh này có va chạm hoặc tai nạn không?** Chỉ trả lời theo những gì "
                    "thấy được. Không rõ thì chọn *Không chắc*, đó là câu trả lời hợp lệ.")
        title = gr.Markdown()
        image = gr.Image(show_label=False, interactive=False, height=560)
        current = gr.State(0)
        outputs = [image, title, current]
        with gr.Row():
            for text, value in ANSWERS.items():
                def answer(i, value=value):
                    record(out, sample, i, value)
                    return show()
                gr.Button(text).click(answer, [current], outputs)
        gr.Button("Quay lại ảnh trước", size="sm").click(undo, None, outputs)
        ui.load(show, None, outputs)
    ui.launch(server_name="127.0.0.1", server_port=7861, inbrowser=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
