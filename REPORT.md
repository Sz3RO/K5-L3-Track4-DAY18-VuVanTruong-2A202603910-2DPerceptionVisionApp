# Cảnh báo va chạm realtime từ ảnh dashcam

> Báo cáo đã điền số liệu thật từ lượt đo test cuối. `verify.py` chỉ đạt khi có demo trong `docs/demo/`.

## 1. Ý tưởng

App nhận một luồng ảnh hoặc webcam rồi dự đoán khung hình nào có nguy cơ va chạm để cảnh báo sớm cho người giám sát. Người dùng ở đây là người theo dõi video dashcam hoặc camera cố định, nơi một cú va chạm cần được báo ngay nhưng cảnh báo chớp từng frame lại gây nhiễu. App không chỉ dán nhãn từng ảnh mà còn giữ xác suất trong vài frame liên tiếp, đếm số lần cảnh báo và lưu mốc thời gian để người dùng kiểm tra lại. Con số mục tiêu là recall trên tập test riêng tối thiểu 0.80; lượt đo thực tế đạt 0.791, gần mục tiêu nhưng chưa vượt, và đã ghi rõ như vậy trong mục 4. Đây là tình huống an toàn nên bỏ sót va chạm tốn kém hơn một vài cảnh báo thừa.

## 2. Dữ liệu (data card)

Dataset được tải từ Kaggle có tên `mdfahimbinamin/car-crash-or-collision-prediction-dataset` theo license Apache 2.0, gồm mười nghìn ảnh dashcam gốc từ BDD100K với hai lớp y là va chạm và n là không va chạm. Phần tự làm của tôi là lọc cân bằng hai lớp, đối chiếu nhãn y/n với tệp annotation đi kèm, rồi nhóm các ảnh có ID liên tiếp thành khối nguồn để chia train, val và test thay vì chia ngẫu nhiên; dataset không có video ID nên đây là giới hạn chống rò rỉ đã ghi rõ. Ảnh gốc và file zip được giữ ngoài Git, chỉ có manifest nhỏ và script tải được commit. Không dùng nguyên dataset có sẵn rồi khai là tự làm; nguồn, license và phần thay đổi đều ghi tại `docs/kaggle_data.md`. Ảnh dashcam có thể lộ biển số nên demo đã làm mờ phần dưới khung hình trước khi lưu.

## 3. Model và train

Bài toán là phân loại nhị phân trên từng khung hình: có va chạm hoặc không. Tôi fine-tune MobileNetV3-Small với trọng số ImageNet, thay lớp cuối bằng hai đầu ra rồi huấn luyện bằng CrossEntropyLoss trên tập train đã lọc. Lý do chọn mô hình nhẹ này là GPU 6GB chạy nhanh, dễ giải thích và vẫn đủ cho ảnh 224 pixel. Ở tập train có dùng lật ngang và thay đổi độ sáng nhẹ; tập val và test chỉ resize chuẩn hóa. Ngưỡng xác suất được chọn trên val theo F1 với điều kiện recall tối thiểu 0.80, không dùng test để chọn ngưỡng. Log huấn luyện nằm ở `docs/train-log.csv`, trọng số ở `models/collision.pt`.

## 4. Đo trung thực

Kết quả test: Recall = 0.791

Đã đo xong trên 573 ảnh test riêng gồm 292 ảnh va chạm và 281 ảnh không va chạm, với ngưỡng 0.45 được chọn trên val. Recall đạt 0.791, precision 0.713, F1 0.750 và accuracy 0.731; recall gần nhưng chưa đạt mục tiêu 0.80 đặt ra ở mục 1, và tôi không chỉnh lại cấu hình trên test. Các dòng metric và số TP/FP/FN/TN nằm trong `docs/test-metrics.txt`. Ba lỗi đã xem ảnh cụ thể: `test/collision/00178.jpg` và `test/collision/02504.jpg` là sót va chạm trong cảnh ban đêm, tối, vật bị che và tín hiệu chỉ rõ qua vài frame liên tiếp; `test/normal/00206.jpg` là báo giả khi xe bán tải màu vàng đi sát bên phải dưới nắng gắt. Ảnh lỗi đã làm mờ biển số tại `docs/error-images/`. Giới hạn của phép đo là ảnh dashcam trong một số điều kiện thời tiết và ánh sáng nhất định; dataset không có video ID nên việc gom khối ảnh liên tiếp chỉ giảm chứ không loại hẳn rò rỉ theo video gốc.

Sót va chạm trong ảnh ban đêm (đã làm mờ biển số):

![Sót va chạm ban đêm](docs/error-images/fn_01.jpg)

Báo giả khi xe bán tải đi sát bên phải dưới nắng gắt:

![Báo giả xe đi ngang](docs/error-images/fp_03.jpg)

## 5. App

App đọc webcam, file video hoặc một chuỗi ảnh test, chuẩn hóa từng khung hình về 224 pixel rồi đưa qua MobileNetV3 đã fine-tune để lấy xác suất va chạm. Khi xác suất vượt ngưỡng trong N frame liên tiếp, app hiện chữ COLLISION, ghi mốc thời gian và lưu vài ảnh cảnh báo; logic N frame và cooldown giúp tín hiệu không chớp theo từng frame. Phần dưới khung hình được làm mờ trước khi lưu demo để giảm nguy cơ lộ biển số. Demo: docs/demo/app-output.mp4. Nếu không có webcam, chạy app trên chuỗi ảnh test để xem lại cách cảnh báo hoạt động.

## 6. Thử nghiệm thêm (tuỳ chọn)

Chưa có thử nghiệm thêm trong bản này. Sau khi có kết quả thật, thử nghiệm dự kiến là so sánh ngưỡng cố định 0.5 với ngưỡng tối ưu chọn trên val, báo rõ cấu hình nào được chọn và kết quả trên cùng tập val. Một hướng khác là thay MobileNetV3 bằng EfficientNet nhẹ hơn để so sánh độ trễ và F1 trên cùng một tập val, rồi mới đo lại test một lần duy nhất.

## 7. Hạn chế và bước tiếp

App sẽ hỏng khi va chạm xảy ra ngoài tầm nhìn của camera, khi xe bị che khuất hoặc khi thời tiết tối làm ảnh nhiễu. Vì mô hình học trên ảnh dashcam nên có thể báo giả khi có vật thể đi ngang gần camera nhưng không va chạm thật. Nếu có thêm một tuần, tôi sẽ xin phép và tự quay thêm vài clip tại chỗ để kiểm tra khả năng chuyển miền, thử augment ánh sáng và mưa trên val, đồng thời thay logic N frame bằng tracking thực tế để bớt báo giả.

## 8. Cách chạy lại

Từ gốc repo, dùng Python 3.12 chứ không dùng python3 3.14 mặc định của máy.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.venv/bin/python -m pip install -r requirements.txt
curl -L -o /tmp/opencode/kaggle/crash-or-not.zip \
  "https://www.kaggle.com/api/v1/datasets/download/mdfahimbinamin/car-crash-or-collision-prediction-dataset"
.venv/bin/python src/prepare_data.py --zip /tmp/opencode/kaggle/crash-or-not.zip
.venv/bin/python src/train.py
.venv/bin/python src/train.py --final
.venv/bin/python src/app.py --image-dir data/kaggle/splits/test --save --no-show
.venv/bin/python src/evaluate.py
python verify.py
```

Zip và ảnh giải nén đặt ngoài Git tại `/tmp/opencode/kaggle/` và `data/kaggle/`; nếu máy khác chạy lại thì tải lại bằng lệnh curl trên rồi chạy `prepare_data.py`. Trọng số tự train ở `models/collision.pt`, ngưỡng và cấu hình ở `models/config.json`, log train ở `docs/train-log.csv`, log test ở `docs/test-metrics.txt`.
