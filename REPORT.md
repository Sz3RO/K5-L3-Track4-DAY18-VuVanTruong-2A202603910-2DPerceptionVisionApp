# Cảnh báo va chạm realtime từ ảnh dashcam

> Báo cáo đã điền số liệu thật. Ba cấu hình đều được chốt trên val trước khi đo test;
> mỗi cấu hình chỉ đo một lượt trên cùng tập test, ghi rõ ở mục 6.

## 1. Ý tưởng

App nhận một luồng ảnh hoặc webcam rồi dự đoán khung hình nào có nguy cơ va chạm để cảnh báo sớm cho người giám sát. Người dùng ở đây là người theo dõi video dashcam hoặc camera cố định, nơi một cú va chạm cần được báo ngay nhưng cảnh báo chớp từng frame lại gây nhiễu. App không chỉ dán nhãn từng ảnh mà còn gom ba frame liên tiếp, giữ xác suất trong vài frame rồi đếm số lần cảnh báo kèm mốc thời gian. Con số mục tiêu là recall trên tập test riêng lớn hơn 0.85 với precision đủ dùng; cấu hình cuối đạt recall 0.886 và precision 0.795, vượt mục tiêu mà không đổi test.

## 2. Dữ liệu (data card)

Dataset được tải từ Kaggle có tên `mdfahimbinamin/car-crash-or-collision-prediction-dataset` theo license Apache 2.0, gồm mười nghìn ảnh dashcam gốc từ BDD100K với hai lớp y là va chạm và n là không va chạm. Phần tự làm của tôi là lọc cân bằng hai lớp, đối chiếu nhãn y/n với tệp annotation đi kèm, rồi nhóm các ảnh có ID liên tiếp thành khối nguồn để chia train, val và test thay vì chia ngẫu nhiên; dataset không có video ID nên đây là giới hạn chống rò rỉ đã ghi rõ. Với cấu hình cuối, tôi tạo thêm các chuỗi ba ảnh liên tiếp trong cùng khối và cùng lớp, dùng nhãn của ảnh giữa. Ảnh gốc và zip nằm ngoài Git, chỉ manifest nhỏ và script được commit. Không dùng nguyên dataset có sẵn rồi khai là tự làm; nguồn, license và phần thay đổi nằm tại `docs/kaggle_data.md`.

## 3. Model và train

Bài toán là phân loại va chạm theo chuỗi ba frame. Cấu hình cuối dùng chung một MobileNetV3-Small đã tải trọng số ImageNet cho từng frame, lấy trung bình 576 chiều đặc trưng rồi đưa qua một lớp tuyến tính hai đầu ra; nhờ đó mô hình thấy được chuyển động mà vẫn chạy tốt trên GPU 6GB. Ảnh được resize 224 pixel; tập train dùng lật ngang và thay đổi độ sáng nhẹ, val và test chỉ resize chuẩn hóa. Huấn luyện sáu epoch bằng AdamW với hệ số học 1e-4. Ngưỡng xác suất 0.25 được chọn trên val theo tiêu chí recall tối thiểu 0.90 rồi tối đa F1, hoàn toàn không dùng test để chọn. Log train tại `docs/train-log.csv`, trọng số cuối tại `models/collision.pt`.

## 4. Đo trung thực

Kết quả test: Recall = 0.886

Kết quả test: Precision = 0.795

Kết quả test: F1 = 0.838

Kết quả test: Accuracy = 0.780

Đã đo trên 177 chuỗi ba frame riêng, gồm 114 chuỗi va chạm và 63 chuỗi không va chạm, với ngưỡng 0.25 chốt từ val. Số TP/FP/FN/TN là 101/26/13/37; các dòng metric nằm trong `docs/test-metrics.txt`. Ba lỗi đã xem ảnh cụ thể: chuỗi 23 và 24 ở đường tuyết phủ, nhiều xe đậu sát lề, tín hiệu va chạm rất nhỏ nên mô hình sót; chuỗi 118 là báo giả tại ngã tư lúc chiều, xe SUV trắng cắt ngang làm mô hình nhầm thành va chạm. Ảnh đã làm mờ biển số tại `docs/error-images/`. Giới hạn của phép đo là cảnh quay dashcam trong vài điều kiện thời tiết và ánh sáng; việc gom khối ảnh liên tiếp chỉ giảm chứ không loại hẳn rò rỉ theo video gốc.

Sót va chạm ở đường có tuyết (đã làm mờ biển số):

![Sót va chạm trong ảnh tuyết](docs/error-images/fn_01.jpg)

Báo giả khi xe cắt ngang ngã tư:

![Báo giả tại ngã tư](docs/error-images/fp_03.jpg)

## 5. App

App đọc webcam, file video hoặc chuỗi ảnh, giữ ba frame gần nhất, đưa qua mạng temporal để lấy xác suất va chạm. Khi xác suất vượt ngưỡng trong N frame liên tiếp, app hiện chữ COLLISION, ghi mốc thời gian và lưu ảnh cảnh báo; logic N frame cùng cooldown ngăn tín hiệu chớp theo từng frame. Phần dưới khung hình được làm mờ trước khi lưu demo để giảm nguy cơ lộ biển số. Demo: docs/demo/app-output.mp4. Nếu không có webcam, chạy app trên chuỗi ảnh test để xem lại cách cảnh báo hoạt động.

## 6. Thử nghiệm thêm (tuỳ chọn)

Tôi thử ba cấu hình. Tất cả đều chốt cấu hình trên val rồi mỗi cấu hình đo một lượt trên cùng tập test; không có cấu hình nào được chỉnh sau khi thấy test.

| Cấu hình | Chọn trên val | Kết quả test | Nơi lưu |
|---|---|---|---|
| 1 · MobileNetV3 một ảnh, ngưỡng 0.45 tối đa F1 | recall val 0.846, F1 0.768 | Recall 0.791 · Precision 0.713 · F1 0.750 | `docs/versions/test-metrics-config1.txt` |
| 2 · cùng model, đổi tiêu chí ưu recall ≥ 0.90, ngưỡng 0.30 | recall val 0.926, F1 0.753 | Recall 0.897 · Precision 0.655 · F1 0.757 | `docs/versions/test-metrics-config2.txt` |
| 3 · temporal ba frame, ngưỡng 0.25 | recall val 0.910, F1 0.852 | **Recall 0.886 · Precision 0.795 · F1 0.838** | `docs/test-metrics.txt` |

Cấu hình 2 có recall test cao nhất nhưng precision thấp, báo giả nhiều; cấu hình 3 có F1 và precision tốt hơn hẳn nên được chọn làm bản nộp. Trọng số và cấu hình của hai cấu hình đầu được giữ trong `models/versions/`.

## 7. Hạn chế và bước tiếp

App sẽ hỏng khi va chạm nằm ngoài tầm nhìn, khi xe bị che khuất hoặc khi tuyết và ánh sáng chiều làm giảm tương phản như hai ảnh sót ở mục 4. Dù đã gom ba frame, nhãn gốc vẫn là sự kiện thời gian nên cửa sổ ba frame đôi khi chưa đủ để thấy rõ cú chạm. Nếu có thêm một tuần, tôi sẽ thử cửa sổ năm frame, thêm dữ liệu tự quay để kiểm tra chuyển miền và thay vị trí camera cho trực diện hơn nhằm giảm báo giả ở ngã tư.

## 8. Cách chạy lại

Từ gốc repo, dùng Python 3.12 chứ không dùng python3 3.14 mặc định của máy.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.venv/bin/python -m pip install -r requirements.txt
curl -L -o /tmp/opencode/kaggle/crash-or-not.zip \
  "https://www.kaggle.com/api/v1/datasets/download/mdfahimbinamin/car-crash-or-collision-prediction-dataset"
.venv/bin/python src/prepare_data.py --zip /tmp/opencode/kaggle/crash-or-not.zip
.venv/bin/python src/train_temporal.py --epochs 6 --recall-target 0.90
.venv/bin/python src/train_temporal.py --epochs 6 --recall-target 0.90 --final
.venv/bin/python src/app.py --temporal --image-dir data/kaggle/splits/test --save --no-show
.venv/bin/python src/evaluate_temporal.py
python verify.py
```

Zip và ảnh giải nén đặt ngoài Git tại `/tmp/opencode/kaggle/` và `data/kaggle/`; nếu máy khác chạy lại thì tải lại bằng lệnh curl trên rồi chạy `prepare_data.py`. Trọng số cuối ở `models/collision.pt`, cấu hình ngưỡng ở `models/config.json`, log train ở `docs/train-log.csv`, log test ở `docs/test-metrics.txt`. Các bản thử nghiệm nằm trong `models/versions/` và `docs/versions/`.
