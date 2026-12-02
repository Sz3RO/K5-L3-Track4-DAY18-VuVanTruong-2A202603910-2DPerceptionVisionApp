# Pipeline cảnh báo va chạm (dataset Kaggle)

| File | Vai trò |
|---|---|
| `prepare_data.py` | Tải/giải nén, lọc nhãn y/n, nhóm theo khối nguồn, chia train/val/test |
| `train.py` | Cấu hình 1 & 2: MobileNetV3 một ảnh; chọn ngưỡng trên val, đo test với `--final` |
| `temporal.py` | Dataset chuỗi 3 frame + model dùng chung backbone cho 3 frame |
| `train_temporal.py` | **Cấu hình cuối**: huấn luyện temporal, chọn ngưỡng trên val, đo test |
| `app.py` | Webcam/video/chuỗi ảnh → xác suất → cảnh báo sau N frame; dùng `--temporal` |
| `evaluate.py`, `evaluate_temporal.py` | Đo lại, chép ảnh lỗi đã làm mờ, viết `docs/error-analysis.md` |
| `common.py` | Đường dẫn, config, logic cảnh báo và metric |

## Kết quả cuối

Cấu hình temporal 3 frame: test recall **0.886**, precision **0.795**, F1 **0.838**.
Ba cấu hình đều chốt trên val, mỗi cấu hình đo test một lần — xem mục 6 của REPORT.

## Chạy lại bản nộp

```bash
.venv/bin/python src/prepare_data.py --zip /tmp/opencode/kaggle/crash-or-not.zip
.venv/bin/python src/train_temporal.py --epochs 6 --recall-target 0.90 --final
.venv/bin/python src/app.py --temporal --image-dir data/kaggle/splits/test --save --no-show
.venv/bin/python src/evaluate_temporal.py
python verify.py
```

Nguồn/license: [docs/kaggle_data.md](../docs/kaggle_data.md) — Kaggle Apache 2.0, gốc BDD100K. Ảnh gốc không commit.
