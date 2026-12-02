# Pipeline cảnh báo va chạm (dataset Kaggle)

| File | Vai trò |
|---|---|
| `prepare_data.py` | Giải nén, lọc nhãn y/n, cân bằng lớp, chia train/val/test theo khối ID |
| `check_leakage.py` | Kiểm ảnh gần trùng giữa test và train; ghép ảnh ID liên tiếp để kiểm giả định cùng video |
| `train.py` | Cấu hình 1 và 2: MobileNetV3 một ảnh (ghi vào `models/versions/`) |
| `temporal.py`, `train_temporal.py` | Cấu hình 3: backbone chung, train trên bộ 3 ảnh cùng lớp (cấu hình cuối) |
| `per_image.py` | Dự đoán theo từng ảnh cho mọi cấu hình; chọn ngưỡng |
| `select_on_val.py` | So ba cấu hình trên val theo từng ảnh, chốt cấu hình và ngưỡng (không đọc test) |
| `evaluate_final.py` | Đo test với cấu hình đã chốt: metric, khoảng tin cậy, phân tích độ sáng, ảnh lỗi đã làm mờ |
| `privacy.py` | Làm mờ biển số, người, nắp capo trước khi lưu ảnh hoặc video |
| `app.py` | Webcam/video/thư mục ảnh → xác suất → cảnh báo sau N frame, có cooldown |
| `check_duplicates.py` | Kiểm ảnh trùng hẳn và gần trùng trong toàn bộ tập đã lọc |
| `review_labels.py` | Tạo contact sheet có in nhãn để xem lướt tập test |
| `blind_review.py` | Rà giấu nhãn một mẫu test ngẫu nhiên, lưu từng câu trả lời |
| `common.py` | Đường dẫn, config, logic cảnh báo và metric theo sự kiện |

## Kết quả cuối (đo theo từng ảnh)

Test recall **0.842**, precision **0.689**, F1 **0.758** trên 573 ảnh, ngưỡng 0.25 chốt trên val.
Xem mục 4 và mục 6 của REPORT.

## Chạy lại

Xem mục 8 của `REPORT.md`.
