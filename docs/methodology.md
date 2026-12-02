# Tiến trình phương pháp và bằng chứng

Tóm tắt trình tự thay đổi để đối chiếu. Chi tiết ở mục 6 của `REPORT.md`.

| Commit | Nội dung | Vai trò của val và test |
|---|---|---|
| `c9b6de2` | Cấu hình 1: model một ảnh | Ngưỡng 0.45 chọn trên val; test recall 0.791 |
| `79f98e0` | Cấu hình 2 (ưu recall, ngưỡng 0.30) và cấu hình 3 (train trên bộ 3 ảnh) | Ngưỡng chọn trên val với recall ≥ 0.90; test recall 0.897 (từng ảnh) và 0.886 (bộ 3 ảnh cùng nhãn) |
| `9cca40e` | Đổi đơn vị đo về từng ảnh, chọn lại bằng `src/select_on_val.py` | Chọn bằng số val, nhưng tiêu chí đổi từ recall ≥ 0.90 thành ≥ 0.85 **sau khi** đã có các kết quả test trên; test recall 0.842 |
| `c6ae7a0` | Thêm bảng rà nhãn 573 ảnh | **Đã rút**: kết luận do script tự điền, nhiều ghi chú sai so với ảnh |
| `6a0c54a` | Kiểm ảnh trùng và gần trùng | Không đổi model hay số liệu |
| `992c983` | App Gradio | Không đổi model hay số liệu |
| (bản hiện tại) | Kiểm tra ngoài `ccd-short` + ảnh normal chưa dùng | Không; model/ngưỡng giữ nguyên, đo một lượt → recall 0.419, FPR 0.368 |

## Điểm cần nói rõ

- Test không được dùng để train hay tính ngưỡng. Tuy vậy, test đã được xem trước khi thiết kế cấu hình 3 và trước khi đổi tiêu chí, nên kết quả có thể hơi lạc quan.
- Nếu giữ recall val ≥ 0.90, cấu hình 1 với ngưỡng 0.35 sẽ được chọn (`docs/val-selection.txt`).
- Script đo test đã chạy nhiều lần với cùng trọng số và ngưỡng để tạo ảnh lỗi và kiểm tái tạo. Số không đổi.
- Con số 0.886 theo bộ 3 ảnh không còn là kết quả chính, vì nhóm ba ảnh cùng nhãn dễ hơn bài toán của app.

## Lệnh tái tạo

```bash
.venv/bin/python src/select_on_val.py --recall-target 0.85   # chỉ đọc val
.venv/bin/python src/evaluate_final.py                       # đọc test, không chọn gì
python verify.py
```
