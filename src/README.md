# Pipeline cảnh báo va chạm (dataset Kaggle)

| File | Vai trò |
|---|---|
| `prepare_data.py` | Tải/giải nén, lọc nhãn y/n, nhóm theo video ID, chia train/val/test theo nguồn |
| `train.py` | Fine-tune MobileNetV3-Small, chọn ngưỡng trên val, đo test với `--final` |
| `app.py` | Webcam/video/chuỗi ảnh → xác suất → cảnh báo sau N frame + cooldown |
| `evaluate.py` | Đo lại trên test, chép ảnh lỗi vào `docs/errors/`, viết `docs/error-analysis.md` |
| `common.py` | Đường dẫn, config, logic cảnh báo và metric |

## Quy định trung thực

1. Dataset Kaggle **Apache 2.0**, gốc BDD100K — ghi rõ nguồn/license ở [docs/kaggle_data.md](../docs/kaggle_data.md).
2. Phần tự làm: lọc/cân bằng, rà nhãn, **chia theo video ID**, fine-tune model.
3. Ngưỡng chọn trên **val**; test chỉ đo một lần bằng `python src/train.py --final`.
4. Không commit ảnh gốc; zip và ảnh nằm ngoài Git (`data/kaggle/` bị ignore).

## Luồng chạy

```bash
.venv/bin/python src/prepare_data.py --zip /tmp/opencode/kaggle/crash-or-not.zip
.venv/bin/python src/train.py
.venv/bin/python src/train.py --final
.venv/bin/python src/app.py --image-dir data/kaggle/splits/test --save --no-show
.venv/bin/python src/evaluate.py
python verify.py
```
