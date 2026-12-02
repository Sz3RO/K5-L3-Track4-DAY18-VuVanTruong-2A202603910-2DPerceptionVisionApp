# Data card — dataset Kaggle va chạm / không va chạm

## Nguồn và license (ghi rõ)

| Mục | Giá trị |
|---|---|
| Dataset | [Car Crash or Collision Prediction Dataset](https://www.kaggle.com/datasets/mdfahimbinamin/car-crash-or-collision-prediction-dataset) |
| Tác giả Kaggle | mdfahimbinamin |
| License | **Apache 2.0** (Kaggle ghi rõ; cho phép dùng, sửa, phân phối kèm ghi công) |
| Nguồn ảnh gốc | [BDD100K](https://www.vis.xyz/bdd100k/) — các frame cách nhau 5 giây từ video dashcam |
| Số lượng gốc | 10.000 ảnh, 2 lớp: `y` = Collision/Accident, `n` = No Collision |
| Tệp chứa | Chỉ dùng thư mục `Compressed` theo hướng dẫn của tác giả |

Không dùng dataset này nguyên vẹn làm của mình. Phần **tải về** là toàn bộ ảnh gốc ở link trên;
phần **tự làm** là lọc/cân bằng, rà nhãn, nhóm theo nguồn và chia train/val/test, cuối cùng
fine-tune model trên tập đã lọc. Điều này được ghi lại trong `REPORT.md` mục 2.

## Cách tải (không cần nhúng token vào repo)

```bash
mkdir -p /tmp/opencode/kaggle
curl -L -o /tmp/opencode/kaggle/crash-or-not.zip \
  "https://www.kaggle.com/api/v1/datasets/download/mdfahimbinamin/car-crash-or-collision-prediction-dataset"
.venv/bin/python src/prepare_data.py --zip /tmp/opencode/kaggle/crash-or-not.zip
```

File zip và ảnh giải nén đặt **ngoài Git** (`data/kaggle/` đã được ignore). Chỉ commit
`data/kaggle/labels.csv` (manifest nhỏ) nếu cần bằng chứng; không commit ảnh.

## Phần tự làm / thay đổi

1. **Lọc và cân bằng**: lấy tối đa 2000 ảnh mỗi lớp (`--max-per-class`), bỏ ảnh trùng tên.
2. **Rà nhãn**: đối chiếu quy ước `y`/`n` trên tên/file annotation đi kèm; gộp thành
   `collision` và `normal`. Nhãn test không tự động lấy từ output model.
3. **Chia theo nguồn**: file chỉ có tên ảnh dạng `00001.jpg`, không có video ID. Ảnh gốc là
   frame cách nhau 5 giây từ cùng một video, nên tôi gom các ảnh có ID liên tiếp thành khối
   mười ảnh và đưa cả khối vào cùng một split theo tỉ lệ 70/15/15. Đây là cách chống rò rỉ
   khi không có video ID; vẫn là giới hạn cần nêu trong REPORT.
4. **Train**: fine-tune MobileNetV3-Small (ImageNet) trên train; scaler/ngưỡng không,
   ngưỡng xác suất chọn trên val; test giữ riêng đến lượt đo cuối.

## Riêng tư

Ảnh BDD100K là ảnh dashcam thực tế, có thể có biển số hoặc khuôn mặt. Vì ảnh không được
commit nên rủi ro phát tán thấp. Khi xuất demo, `src/app.py` làm mờ phần dưới khung hình
trước khi lưu `docs/demo/`; nếu vẫn thấy biển số/khuôn mặt nhận diện được thì phải làm mờ
thủ công hoặc bỏ ảnh đó trước khi nộp.

## Kiểm tra chéo

- `data/kaggle/labels.csv`: cột `source`, `label`, `split` — cùng `source` không xuất hiện ở 2 split.
- `docs/train-log.csv`: log huấn luyện.
- `docs/test-metrics.txt`, `docs/error-analysis.md`, `docs/errors/`: số liệu và ảnh lỗi thật.
