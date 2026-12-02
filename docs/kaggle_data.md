# Data card — dataset Kaggle va chạm / không va chạm

## Nguồn và license (ghi rõ)

| Mục | Giá trị |
|---|---|
| Dataset | [Car Crash or Collision Prediction Dataset](https://www.kaggle.com/datasets/mdfahimbinamin/car-crash-or-collision-prediction-dataset) |
| Tác giả Kaggle | mdfahimbinamin |
| License | **Apache 2.0** (Kaggle ghi rõ; cho phép dùng, sửa, phân phối kèm ghi công) |
| Nguồn ảnh gốc | [BDD100K](https://www.vis.xyz/bdd100k/) — ảnh dashcam; ảnh ID liên tiếp phần lớn là cảnh khác nhau (`docs/consecutive-ids.jpg`) |
| Số lượng gốc | 10.000 ảnh, 2 lớp: `y` = Collision/Accident, `n` = No Collision |
| Tệp chứa | Chỉ dùng thư mục `Compressed` theo hướng dẫn của tác giả |

Không dùng dataset này nguyên vẹn làm của mình. Phần **tải về** là toàn bộ ảnh gốc ở link trên;
phần **tự làm** là lọc/cân bằng, đối chiếu nhãn với file gốc, nhóm theo nguồn và chia train/val/test, cuối cùng
fine-tune model trên tập đã lọc. Điều này được ghi lại trong `REPORT.md` mục 2.

## Cách tải (không cần nhúng token vào repo)

```bash
mkdir -p /tmp/kaggle
curl -L -o /tmp/kaggle/crash-or-not.zip \
  "https://www.kaggle.com/api/v1/datasets/download/mdfahimbinamin/car-crash-or-collision-prediction-dataset"
.venv/bin/python src/prepare_data.py --zip /tmp/kaggle/crash-or-not.zip
```

File zip và ảnh giải nén đặt **ngoài Git** (`data/kaggle/` đã được ignore). Chỉ commit
`data/kaggle/labels.csv` (manifest nhỏ) nếu cần bằng chứng; không commit ảnh.

## Phần tự làm / thay đổi

1. **Lọc và cân bằng**: lấy tối đa 2000 ảnh mỗi lớp (`--max-per-class`), bỏ ảnh trùng tên.
2. **Đối chiếu nhãn với file gốc** (không phải rà từng ảnh): đối chiếu quy ước `y`/`n` trên tên/file annotation đi kèm; gộp thành
   `collision` và `normal`. Nhãn test không tự động lấy từ output model.
3. **Chia theo nguồn**: file chỉ có tên ảnh dạng `00001.jpg`, không có video ID. Tôi gom
   các ảnh có ID liên tiếp thành khối mười ảnh và đưa cả khối vào cùng một split theo tỉ lệ
   70/15/15 (train 2.808, val 612, test 573 ảnh). Kiểm bằng mắt sau đó cho thấy ảnh ID liên
   tiếp phần lớn là cảnh khác nhau, nên rò rỉ chủ yếu được kiểm bằng ảnh gần trùng:
   `src/check_leakage.py` chỉ thấy 1/573 ảnh test gần trùng train (`docs/leakage-check.txt`).
4. **Train**: fine-tune MobileNetV3-Small (ImageNet) trên train; cấu hình và ngưỡng chọn trên
   val theo từng ảnh (`src/select_on_val.py`); test đo với cấu hình đã chốt (`src/evaluate_final.py`), lịch sử đo ở mục 6 của REPORT.

## Riêng tư

Ảnh BDD100K là ảnh dashcam thực tế, có biển số và người đi đường. Ảnh gốc không được commit.
Mọi ảnh đưa lên repo (demo, ảnh lỗi) đi qua `src/privacy.py`: YOLO11n tìm xe và người, làm mờ
65% dưới mỗi box xe (vùng biển số), toàn bộ box người và dải nắp capo.

## Kiểm tra chéo

- `data/kaggle/labels.csv`: cột `source`, `label`, `split` — cùng `source` không xuất hiện ở 2 split.
- `docs/train-log.csv`: log huấn luyện.
- `docs/test-metrics.txt`, `docs/error-analysis.md`, `docs/error-images/`: số liệu và ảnh lỗi thật.
