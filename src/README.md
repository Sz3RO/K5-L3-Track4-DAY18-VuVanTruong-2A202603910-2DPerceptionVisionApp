# Pipeline phát hiện va chạm realtime

| File | Vai trò |
|---|---|
| `common.py` | Đường dẫn, công thức đặc trưng, logic cảnh báo, metric theo sự kiện |
| `extract_frames.py` | Trích frame từ clip, tạo contact sheet để soát nhãn |
| `annotate_events.py` | Đánh dấu mốc va chạm bằng tay (phím `e`), ghi `data/events.csv` |
| `features.py` | YOLO11n + ByteTrack → `data/features.csv` (7 đặc trưng/frame) |
| `train.py` | Train MLP phân loại va chạm, chọn ngưỡng/N trên val, đo test với `--final` |
| `app.py` | Chạy realtime webcam hoặc video file, vẽ box + cảnh báo |
| `evaluate.py` | Đo lại trên test, xuất `docs/error-analysis.md` kèm ảnh lỗi |

## Nguyên tắc trung thực

1. **Chia theo nguồn**: tên clip quyết định split (`train_` / `val_` / `test_`).
2. **Scaler fit trên train**, cấu hình (`p_threshold`, `n_frames`, `cooldown`) chọn trên **val**.
3. **Test chỉ đo một lần** bằng `python src/train.py --final` sau khi chốt.
4. Mô hình tự train là `models/collision.pt`. YOLO11n chỉ là detector/feature
   extractor pretrained — phải ghi rõ điều này trong REPORT mục 3.

## Đặc trưng (7 chiều, cùng công thức lúc train và lúc chạy app)

`gap, dist, iou, approach, speed, nobj, conf` — xem `common.py::frame_features`.
Cảnh báo khi xác suất vượt ngưỡng trong **N frame liên tiếp**, có cooldown
để không chớp theo từng frame.

Xem [hướng dẫn thu thập dữ liệu](../docs/data_collection.md).
