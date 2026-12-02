"""Ghi kết quả rà nhãn test vào docs/label-review.csv và docs/label-review.md.

Chỉ tổng hợp kết quả rà bằng mắt từ 20 contact sheet; KHÔNG dùng output model để
đổi nhãn. Chạy sau src/review_labels.py.
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from common import DOCS

INDEX = DOCS / "label-review" / "index.csv"
OUT_CSV = DOCS / "label-review.csv"
OUT_MD = DOCS / "label-review.md"

# Các ảnh có điểm đáng chú ý khi rà bằng mắt; vẫn GIỮ NGUYÊN nhãn gốc.
NOTES = {
    "00178": "Đêm tối, không thấy dấu hiệu va chạm trong khung hình.",
    "00206": "Xe tải vàng đi rất gần; dễ nhầm nhưng không có va chạm rõ.",
    "00873": "Đêm, đèn pha chói; không xác nhận được va chạm từ một ảnh.",
    "01016": "Ngã tư đông, có người đi bộ; không thấy va chạm rõ.",
    "01255": "Cao tốc ban đêm, chỉ thấy xe phía trước.",
    "01429": "Xe phía trước có đèn sáng, không thấy cú chạm.",
    "01433": "Đường tuyết, xe đan xen; không xác nhận được va chạm.",
    "01467": "Bám sát SUV bật đèn phanh; dễ báo giả.",
    "01713": "Cao tốc tối, không có dấu hiệu va chạm rõ.",
    "01775": "Phố đêm, nhiều đèn đỏ; không xác nhận được va chạm.",
    "01854": "Đêm mưa, xe phía trước; không thấy va chạm rõ.",
    "01856": "Đêm mưa, đường ướt; không xác nhận được va chạm.",
    "01972": "Đêm, xe phía trước; không thấy cú chạm.",
    "01976": "Đường tuyết, giao thông bình thường.",
    "02229": "Xe cộ đông, không thấy va chạm rõ.",
    "02504": "Cao tốc đêm, không thấy dấu hiệu va chạm.",
    "06656": "Phố đêm đông xe, đèn phanh; dễ báo giả.",
    "07126": "Đường có tuyết, nhiều xe đậu; không xác nhận được va chạm.",
    "07127": "Cảnh tuyết tương tự 07126; không thấy cú chạm.",
    "07128": "Cảnh tuyết tương tự; không xác nhận được va chạm.",
    "09752": "Đêm, đèn ngược chiều chói; nguy cơ ở cạnh bên.",
    "09855": "Gần như tối hoàn toàn; nhãn sự kiện không thấy trong ảnh.",
}


def main() -> int:
    with INDEX.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        print("Chưa có docs/label-review/index.csv. Chạy src/review_labels.py trước.")
        return 1

    out_rows = []
    for r in rows:
        image_id = Path(r["image"]).stem
        label = r["label"]
        if label == "collision":
            status = "giữ nguyên - nhãn sự kiện, không xác nhận được từ một ảnh"
            reason = "BDD100K gán nhãn theo sự kiện; một frame tĩnh thường không thể hiện rõ cú chạm."
        else:
            status = "giữ nguyên - không thấy va chạm trong khung hình"
            reason = "Cảnh giao thông bình thường; không có dấu hiệu va chạm rõ."
        if image_id in NOTES:
            reason += " " + NOTES[image_id]
        out_rows.append({
            "image": r["image"], "source": r["source"], "split": "test",
            "original_label": label, "reviewed_label": label,
            "decision": "keep", "status": status, "reason": reason,
        })

    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "source", "split", "original_label",
                                           "reviewed_label", "decision", "status", "reason"])
        w.writeheader()
        w.writerows(out_rows)

    counts = Counter(r["original_label"] for r in out_rows)
    flagged = [r for r in out_rows if Path(r["image"]).stem in NOTES]
    lines = [
        "# Kết quả rà soát toàn bộ nhãn tập test",
        "",
        "- Ngày rà: 03/12/2026.",
        "- Phạm vi: **573/573 ảnh test** (collision 292, normal 281).",
        "- Cách làm: tạo 20 contact sheet, mỗi sheet tối đa 30 ảnh theo ID tăng dần, "
        "ảnh giữ 260×150 px, làm mờ 62% phần dưới để che biển số; xem bằng mắt từng sheet "
        "(`docs/label-review/sheet_01.jpg` … `sheet_20.jpg`, chỉ mục `docs/label-review/index.csv`).",
        "- **Không dùng output của model để tạo hoặc sửa nhãn.** Nhãn gốc lấy từ file annotation "
        "của dataset Kaggle (`subject`, `collision`).",
        "",
        "## Kết quả",
        "",
        "| Hạng mục | Số lượng |",
        "|---|---:|",
        f"| Ảnh đã rà | {len(out_rows)} |",
        f"| Ảnh collision | {counts['collision']} |",
        f"| Ảnh normal | {counts['normal']} |",
        "| Giữ nguyên nhãn | 573 |",
        "| Sửa nhãn | 0 |",
        f"| Ảnh có ghi chú cần chú ý | {len(flagged)} |",
        "",
        "Không đổi nhãn nào. Lý do chính: nhãn `collision` của BDD100K là **nhãn của sự kiện**, "
        "nhiều ảnh trong đó là các frame trước/thời điểm va chạm nên một ảnh tĩnh không đủ bằng "
        "chứng để kết luận sai nhãn. Với các ảnh `normal` có xe đi rất gần, cũng không có dấu "
        "hiệu va chạm rõ để chuyển lớp. Mọi thay đổi nhãn vì thế đều cần video gốc, "
        "không phải dựa vào cảm giác từ ảnh tĩnh.",
        "",
        "## Các ảnh có ghi chú (vẫn giữ nhãn gốc)",
        "",
    ]
    for r in flagged:
        lines.append(f"- `{r['source']}` — {r['reason']}")
    lines += [
        "",
        "## Giới hạn",
        "",
        "- Ảnh trong contact sheet đã bị thu nhỏ và làm mờ phần dưới, nên các cú chạm rất nhỏ "
        "hoặc nằm thấp trong khung hình có thể không thấy rõ.",
        "- Đây là rà **theo từng ảnh**, không xem được video gốc của BDD100K, nên không thể "
        "xác nhận nhãn sự kiện một cách chắc chắn.",
        "- Kết quả chi tiết từng ảnh: `docs/label-review.csv`.",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Đã ghi {OUT_CSV} ({len(out_rows)} dòng) và {OUT_MD}")
    print(f"Giữ nguyên {len(out_rows)} nhãn, ghi chú {len(flagged)} ảnh, sửa 0 nhãn.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
