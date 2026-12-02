# Phát hiện va chạm realtime từ webcam và video

> Khung báo cáo. Các chỗ `<...>` là số thật sẽ điền sau khi bạn quay clip, chạy pipeline và đo test.
> Chạy `python verify.py` lúc này sẽ **CHƯA ĐẠT** — cố tình như vậy để không bịa số liệu trước khi có dữ liệu thật.

## 1. Ý tưởng

App dùng camera để nhận diện hai vật thể đang tiến lại gần nhau và phát cảnh báo va chạm theo thời gian thực cho người dùng. Người dùng ở đây là người cần giám sát một bàn thao tác, kệ hàng hoặc khu thử nghiệm nhỏ, nơi va chạm cần được báo ngay nhưng cảnh báo chớp từng frame lại gây nhiễu. App không chỉ vẽ hộp mà còn đếm số sự kiện va chạm và ghi thời điểm xảy ra để người dùng kiểm tra lại. Con số cho biết app dùng được là recall sự kiện va chạm trên clip test riêng tối thiểu 0.80, đồng thời không quá một báo giả mỗi phút. App ưu recall vì đây là tình huống an toàn: bỏ sót va chạm tốn kém hơn một vài cảnh báo thừa.

## 2. Dữ liệu (data card)

Dữ liệu là bốn clip tự quay bằng điện thoại, mỗi clip là một nguồn riêng biệt về bàn, góc máy và ánh sáng. Tên clip quyết định split ngay từ lúc quay: hai clip train, một clip val và một clip test, không chia ngẫu nhiên theo frame nên không rò rỉ frame liền nhau. Vật thể là xe đồ chơi hoặc chai, cốc; không quay người lạ, không để lộ biển số, và nếu có người trong khung thì xin phép cùng làm mờ trước khi chia sẻ. Nhãn sự kiện va chạm do chính người xem clip đánh dấu thời điểm bằng tay, không lấy từ output của model; nhãn test đã rà lại từng sự kiện. Không dùng dataset Kaggle trong bản này; phần tải về duy nhất là trọng số YOLO11n pretrained của Ultralytics, đóng vai trò detector và ghi rõ nguồn cùng giấy phép AGPL-3.0.

## 3. Model và train

Bài toán là phân loại nhị phân theo thời gian cho từng frame: đang va chạm hoặc không. YOLO11n pretrained kết hợp ByteTrack chỉ trích xuất bảy đặc trưng hình học gồm khoảng hở, khoảng cách tâm, IoU, tốc độ lại gần, tốc độ tuyệt đối, số vật thể và độ tin cậy; detector này không được tự train. Phần tự train là mạng MLP nhỏ ba lớp trong `models/collision.pt`, huấn luyện bằng BCELoss trên chính clip của bạn với scaler chỉ fit trên tập train. Lý do chọn đặc trưng hình học là nó chạy nhanh trên GPU 6GB và giải thích được: va chạm là khoảng cách giảm về không trong vài frame liên tiếp. Cấu hình ngưỡng xác suất, số frame liên tiếp và cooldown được chọn trên val, không phải trên test. Log huấn luyện ở `docs/train-log.csv`.

## 4. Đo trung thực

Kết quả test: Recall = <chưa đo>

Chưa có số liệu vì clip test và nhãn sự kiện chưa được cung cấp. Sau khi chạy pipeline, dòng metric thật sẽ được ghi tự động vào `docs/test-metrics.txt` với các chỉ số recall, precision, F1 và số báo giả mỗi phút, kèm số clip test, số frame, số sự kiện thật và các mốc thời gian đối chiếu. Phép đo là theo sự kiện, không theo từng frame: một cảnh báo được khớp với một va chạm thật nếu chênh nhau không quá 0.5 giây. Ngưỡng và số frame liên tiếp đã chốt trên val trước khi chạy lượt test duy nhất. Ba lỗi thật sẽ được kèm ảnh trong `docs/error-analysis.md` và `docs/errors/`, với giới hạn là clip quay trong điều kiện ánh sáng và nền hạn chế.

## 5. App

App mở webcam hoặc một file video, chạy detector và tracker trên từng frame, sau đó đưa bảy đặc trưng vào bộ phân loại đã train để tính xác suất va chạm. Khi xác suất vượt ngưỡng trong N frame liên tiếp, app hiện chữ COLLISION màu đỏ, vẽ hộp quanh các vật thể kèm ID, ghi mốc thời gian vào file log và lưu một số ảnh cảnh báo. Logic N frame và cooldown giúp cảnh báo ổn định thay vì chớp theo từng frame. Demo: docs/demo/app-output.mp4. Nếu không quay được webcam, app chạy lại trên clip test và xuất cùng định dạng để Coach kiểm tra.

## 6. Thử nghiệm thêm (tuỳ chọn)

Chưa có thử nghiệm thêm trong bản khung này. Sau khi có dữ liệu thật, thử nghiệm dự kiến là so sánh giữa cảnh báo sau N frame liên tiếp và cảnh báo ngay khi vượt ngưỡng một frame, trên cùng tập val với cùng một model. Kết quả sẽ được ghi rõ là cấu hình nào được chọn và lý do, đồng thời giữ nguyên tập test cho lượt đo cuối.

## 7. Hạn chế và bước tiếp

App sẽ hỏng khi vật thể quá nhỏ so với khung hình, khi hai vật bị che khuất làm tracker đổi ID, hoặc khi va chạm diễn ra nhanh hơn số frame liên tiếp cần thiết để cảnh báo. Ánh sáng yếu và nền có nhiều vật chuyển động cũng làm tăng báo giả. Nếu có thêm một tuần, tôi sẽ quay thêm nguồn ở buổi khác, thử augment độ sáng và tốc độ di chuyển, đồng thời cải thiện tracker bằng cách hiệu chỉnh ngưỡng confidence trên val trước khi đo lại test.

## 8. Cách chạy lại

Từ gốc repo, dùng Python 3.12 chứ không dùng python3 3.14 mặc định của máy.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/extract_frames.py --stride 15
.venv/bin/python src/features.py --frame-stride 2
.venv/bin/python src/train.py
.venv/bin/python src/train.py --final
.venv/bin/python src/app.py --source 0 --save
.venv/bin/python src/evaluate.py
python verify.py
```

Dữ liệu đặt tại `data/videos/` với tên `train_*.mp4`, `val_*.mp4`, `test_*.mp4`; nhãn sự kiện tại `data/events.csv`; trọng số tự train tại `models/collision.pt` và cấu hình ngưỡng tại `models/config.json`. Trọng số detector `yolo11n.pt` sẽ được Ultralytics tải tự động về gốc repo nếu chưa có; nếu lưu ngoài Git thì ghi link và vị trí đặt lại vào đây. Log train ở `docs/train-log.csv`, log test ở `docs/test-metrics.txt`.
