# Hướng dẫn tự quay dữ liệu cho app phát hiện va chạm

Mục tiêu: **4 clip, mỗi clip là một nguồn riêng**. Chia train/val/test theo clip
ngay từ lúc quay — trước mọi augmentation. Không chia ngẫu nhiên theo frame.

## 1. Chuẩn bị

- Điện thoại, tripod hoặc đặt máy cố định (không cầm tay lắc).
- Vật thể: **2 xe đồ chơi** hoặc **2 chai/cốc** (COCO detector nhận tốt car/bottle/cup).
- Bàn/bề mặt phẳng, nền trơn. **Không quay người lạ, không để lộ biển số**;
  nếu có người trong khung thì xin phép và làm mờ trước khi đưa vào repo.
- Mỗi clip dài 30–45 giây, 720p trở lên, khung hình cố định.

## 2. Bốn clip (đặt tên đúng mẫu)

Copy vào `data/videos/`:

| Tên file | Split | Nguồn khác nhau |
|---|---|---|
| `train_01.mp4` | train | Bàn A, ánh sáng buổi sáng |
| `train_02.mp4` | train | Bàn B, góc máy hơi lệch |
| `val_01.mp4` | val | Bàn C / khăn nền khác màu |
| `test_01.mp4` | test | Bàn D / buổi chụp khác, ánh sáng khác |

Mỗi clip: **8–12 lần va chạm có chủ đích** (đẩy nhẹ 2 vật vào nhau),
xen kẽ các đoạn đi tự do, dừng lại, đi ngang sát nhau **mà không chạm**
(đây là ca báo giả bạn sẽ phân tích). Giữ nhịp quay tự nhiên.

## 3. Gán nhãn sự kiện (bắt buộc, làm bằng tay)

Bạn xem từng clip và ghi **thời điểm va chạm thật** (giây) vào `data/events.csv`:

```csv
video,event_t_sec,event_type
train_01.mp4,3.42,collision
train_01.mp4,7.10,collision
val_01.mp4,2.85,collision
test_01.mp4,4.20,collision
```

- Có thể dùng công cụ hỗ trợ (nhấn `e` tại thời điểm va chạm):

  ```bash
  .venv/bin/python src/annotate_events.py --video data/videos/test_01.mp4
  ```

- **Không** dùng output của model để tạo nhãn test. Test phải rà tay từng sự kiện.
- Nếu nhãn nháp do tool tạo ra, hãy xem lại và sửa trước khi đo.

## 4. Các bước chạy tiếp theo

```bash
# Trích frame đại diện (xem ảnh lỗi / làm demo / hỗ trợ soát nhãn)
.venv/bin/python src/extract_frames.py --stride 15

# YOLO11n + ByteTrack trích đặc trưng hình học (không train ở bước này)
.venv/bin/python src/features.py --frame-stride 2

# Train + chọn cấu hình trên val (chưa đụng vào test)
.venv/bin/python src/train.py

# Khi hài lòng: chốt cấu hình, đo test MỘT lần
.venv/bin/python src/train.py --final

# Chạy app realtime / xem lại trên clip test
.venv/bin/python src/app.py --source 0 --save
.venv/bin/python src/app.py --source data/videos/test_01.mp4 --save --no-show

# Xuất lại metric test + ảnh lỗi
.venv/bin/python src/evaluate.py
```

## 5. Kiểm tra chéo trước khi nộp

- `data/manifest.csv`: mỗi clip có đúng split `train`/`val`/`test`.
- `data/events.csv`: có sự kiện cho **val và test**, đã rà tay.
- `docs/train-log.csv`, `docs/test-metrics.txt`, `docs/error-analysis.md` có số thật.
- `docs/demo/app-output.mp4` hoặc vài `docs/demo/alert_*.jpg` tồn tại.
- `python verify.py` báo **ĐẠT KIỂM TRA ĐỊNH DẠNG**.
