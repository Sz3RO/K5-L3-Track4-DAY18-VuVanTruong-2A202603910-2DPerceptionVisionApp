# Cảnh báo va chạm từ ảnh dashcam

> Số chính trong báo cáo đo **theo từng ảnh**, vì đó là cái app thật gặp. Cấu hình và ngưỡng
> được chọn bằng số val (`docs/val-selection.txt`). Tập test đã được đo ở các bản trước, nên không
> còn hoàn toàn "chưa thấy"; mục 6 ghi rõ lịch sử đo, sai sót phương pháp và cách đã sửa.

## 1. Ý tưởng

Người dùng là người theo dõi video dashcam hoặc camera giao thông, cần được báo khi một khung hình có dấu hiệu va chạm để xem lại ngay, thay vì xem tua toàn bộ. Sót một vụ va chạm tốn kém hơn một lần báo giả, vì vậy chỉ số chính là **recall trên tập test riêng, mục tiêu ≥ 0.85**, kèm precision để biết mức báo giả. App không chỉ dán nhãn từng ảnh: nó chỉ bật cảnh báo khi xác suất vượt ngưỡng trong N = 3 frame liên tiếp, có cooldown, đếm số lần cảnh báo và ghi mốc thời gian. Kết quả cuối: recall test **0.842** (khoảng tin cậy 95%: 0.801–0.883), precision **0.689**. Recall hụt nhẹ mục tiêu 0.85, nhưng mốc này vẫn nằm trong khoảng tin cậy.

## 2. Dữ liệu (data card)

**Nguồn tải về:** Kaggle `mdfahimbinamin/car-crash-or-collision-prediction-dataset`, license Apache 2.0. Gồm 10.000 ảnh dashcam gốc từ BDD100K, hai lớp `y` (va chạm) và `n` (không va chạm). Nhãn có sẵn trong dataset, tôi không tự gán nhãn mới. Chi tiết nguồn ở `docs/kaggle_data.md`.

**Phần tự làm:**
- Lọc và cân bằng tối đa 2.000 ảnh mỗi lớp, còn **3.993 ảnh** (`src/prepare_data.py`, manifest ở `data/kaggle/labels.csv`).
- Chia theo khối 10 ID liên tiếp, tỉ lệ 70/15/15: train 2.808 ảnh (1.403 va chạm / 1.405 không), val 612 (298/314), test 573 (292/281).
- Kiểm rò rỉ bằng `src/check_leakage.py`: chỉ 1 trên 573 ảnh test gần trùng với một ảnh train (`docs/leakage-check.txt`). Kiểm trùng hẳn và gần trùng bằng `src/check_duplicates.py`: 1 nhóm trùng md5 trong train, 5 cặp gần trùng, chỉ 1 cặp khác split (`docs/duplicate-check.txt`).
- Kiểm bằng mắt giả định "ID liên tiếp là frame của cùng một video" (`docs/consecutive-ids.jpg`): giả định này **không đúng nói chung**. Ảnh ID liên tiếp phần lớn là cảnh khác nhau (ngày/đêm, đường khác), xem mục 6. Một số ảnh như 07126–07128 có thể cùng một chuyến xe; Kaggle ghi ảnh được tách từ video "within 5-second intervals". Vì không có video ID, vẫn có thể còn rò rỉ theo video mà phép so ảnh gần trùng không bắt được.

**Soát nhãn:**
- Nhãn 573/573 ảnh test khớp với cột `collision` trong file annotation gốc, tức là không gán nhầm khi xử lý. Điều này không chứng minh nhãn gốc đúng với nội dung ảnh.
- Tôi mới **xem lướt** tập test qua 20 contact sheet có in nhãn (`docs/label-review/`), chưa rà từng ảnh test theo yêu cầu của RULES. Nhiều ảnh `collision` tôi không phân biệt được với cảnh giao thông bình thường. Không nhãn nào được sửa.
- Trang Kaggle chỉ định nghĩa `y` là "Collision/Accident" và `n` là "No Collision/No Accident", không nói ai gán, gán theo ảnh hay theo video. Vì vậy "nhãn mô tả cả sự kiện" hay "nhãn mô tả nguy cơ" đều chỉ là giả thuyết.
- Bảng rà nhãn ở commit `c6ae7a0` đã được rút vì kết luận do script tự điền và nhiều ghi chú sai so với ảnh.
- **Rà giấu nhãn 100 ảnh test ngẫu nhiên** (`src/blind_review.py`, kết quả ở `docs/blind-review.md`): tôi chỉ thấy ảnh, không thấy nhãn gốc hay dự đoán của model. Câu trả lời khớp nhãn gốc 61/100. Trong 51 ảnh có nhãn gốc `collision`, tôi chỉ thấy va chạm ở 16 ảnh; trong 49 ảnh `normal`, tôi trả lời không va chạm ở 45 ảnh. Nghĩa là phần lớn nhãn `collision` không được xác nhận khi nhìn nhanh một ảnh tĩnh.
- Đây là lượt rà nhanh, trung bình 1,4 giây mỗi ảnh và không có câu "không chắc" nào, nên chỉ là dấu hiệu ban đầu. Nó chưa đủ để kết luận nhãn gốc sai, và không được dùng để sửa nhãn hay chọn model.

**Riêng tư:** ảnh gốc không được commit. Mọi ảnh đưa lên repo (ảnh lỗi, demo) đi qua `src/privacy.py`: YOLO11n tìm xe và người rồi làm mờ phần dưới xe, người và nắp capo. Xe hoặc người mà YOLO bỏ sót sẽ không được làm mờ.

## 3. Model và train

Đây là bài toán phân loại ảnh hai lớp. Cấu hình cuối (cấu hình 3) dùng MobileNetV3-Small với trọng số ImageNet, chọn vì nhẹ, chạy realtime trên GPU 6 GB và cả trên CPU.

Khi train, mỗi mẫu là một bộ 3 ảnh cùng lớp có ID gần nhau. Backbone dùng chung tính đặc trưng 576 chiều cho từng ảnh, lấy **trung bình** ba đặc trưng rồi đưa qua một lớp tuyến tính. Phép trung bình không phụ thuộc thứ tự nên mô hình **không học chuyển động**. Thực chất nó học từ các bộ ba ảnh cùng nhãn. Khi suy luận, đưa cùng một ảnh vào cả 3 vị trí thì mô hình trở thành một bộ phân loại từng ảnh.

Ảnh được resize về 224 px. Train dùng lật ngang và thay đổi nhẹ độ sáng/tương phản; val và test chỉ resize rồi chuẩn hoá. Huấn luyện 6 epoch, AdamW, learning rate 1e-4.

Ngưỡng 0.25 được chọn trên val theo từng ảnh, tiêu chí: đạt recall ≥ 0.85 rồi tối đa F1 (`src/select_on_val.py`). Log train ở `docs/train-log.csv`, trọng số ở `models/collision.pt`, cấu hình ở `models/config.json`.

## 4. Đo trung thực

Kết quả test: Recall = 0.842

Kết quả test: Precision = 0.689

Kết quả test: F1 = 0.758

Kết quả test: Accuracy = 0.726

Đo trên 573 ảnh test (292 va chạm, 281 không), với mô hình và ngưỡng 0.25 đã chốt trên val. TP/FP/FN/TN = 246/111/46/170. Khoảng tin cậy 95% bằng bootstrap: recall 0.801–0.883, precision 0.637–0.738. Tất cả số liệu nằm ở `docs/test-metrics.txt`, dự đoán từng ảnh ở `docs/test-predictions.csv`.

**Phân tích theo độ sáng:** ảnh tối (độ sáng trung bình < 70, 249 ảnh) có recall chỉ **0.784**, ảnh sáng là **0.886**. Mô hình sót va chạm vào ban đêm nhiều hơn rõ rệt.

Dưới đây là bốn lỗi mô hình tự tin nhất (xa ngưỡng nhất), chọn tự động trong `src/evaluate_final.py`. Danh sách ở `docs/error-candidates.csv`, phân tích đầy đủ ở `docs/error-analysis.md`.

1. **Sót, ảnh `09855`, p = 0.00.** Cao tốc ban đêm, gần như tối hoàn toàn, chỉ thấy vài đèn hậu ở xa. Trong khung hình không có dấu hiệu va chạm nào nhìn thấy được, nên có thể nhãn không mô tả riêng khung hình này (giả thuyết). Kết hợp với thiếu sáng, mô hình không có tín hiệu để bắt.
   ![Sót va chạm: cao tốc ban đêm](docs/error-images/fn_01.jpg)
2. **Sót, ảnh `09752`, p = 0.00.** Phố ban đêm, đèn pha ngược chiều gây chói, một xe áp sát bên phải. Nguy cơ nằm ở phía bên, trong vùng tối, trong khi mô hình chủ yếu dựa vào xe phía trước.
   ![Sót va chạm: phố đêm, chói đèn](docs/error-images/fn_02.jpg)
3. **Báo giả, ảnh `06656`, p = 1.00.** Phố Manhattan ban đêm, xe đứng sát nhau bật đèn phanh, có đống tuyết bên đường. Cảnh dày đặc, xe gần và đèn đỏ khiến mô hình nhầm thành va chạm.
   ![Báo giả: phố đêm đông xe](docs/error-images/fp_01.jpg)
4. **Báo giả, ảnh `01467`, p = 1.00.** Ban ngày, đang bám sát một chiếc SUV bật đèn phanh ở làn nhập. Cùng một kiểu với lỗi 3: mô hình học lối tắt "xe phía trước rất gần + đèn phanh = va chạm".
   ![Báo giả: bám sát xe đèn phanh](docs/error-images/fp_02.jpg)

**Giới hạn của phép đo:**
- Test chỉ gồm ảnh BDD100K, phần lớn ở New York, chưa có dữ liệu của miền khác.
- Nhãn test lấy từ dataset và chưa được rà từng ảnh. Nhiều ảnh `collision` không có va chạm nhìn thấy được, nên số đo phản ánh mức khớp với nhãn Kaggle, chưa chắc là khả năng nhận ra va chạm thật.
- Mỗi ảnh là một cảnh độc lập, nên số này đo bộ phân loại từng frame, chưa đo logic N frame trên video thật.

## 5. App

`src/app.py` đọc webcam, file video hoặc một thư mục ảnh, tính xác suất va chạm cho từng frame. App chỉ bật **COLLISION!** khi xác suất vượt ngưỡng trong N = 3 frame liên tiếp, có cooldown 0.8 giây để cảnh báo không chớp theo từng frame. Mỗi lần cảnh báo được ghi mốc thời gian vào `docs/demo/events.csv` cùng ảnh chụp. Với video, app giữ 3 frame gần nhất làm đầu vào. Trước khi lưu, biển số, người và nắp capo được làm mờ.

Demo: docs/demo/app-output.mp4. Demo dùng 40 ảnh test đầu tiên theo thứ tự ID (có cả hai lớp), mỗi ảnh giữ 4 frame để mô phỏng một clip ngắn; bộ đếm N frame và cooldown được đặt lại khi sang ảnh mới vì các ảnh là cảnh độc lập. Góc phải hiện nhãn thật, chữ màu cam khi app sai. Kết quả trên 40 ảnh này là TP = 12, FP = 11, FN = 1, TN = 16: app bắt gần hết va chạm nhưng vẫn báo giả nhiều, khớp với precision ở mục 4.

Ngoài ra có app web Gradio (`app.py` ở gốc repo, chạy `.venv/bin/python app.py`) cho tải ảnh hoặc video lên. App này mới chạy ở máy, chưa deploy công khai; cách deploy ở `DEPLOY_HF.md`.

## 6. Thử nghiệm thêm (tuỳ chọn)

Tôi so sánh ba cấu hình. Cả ba được so **theo từng ảnh trên val**, cùng một tiêu chí: recall ≥ 0.85 rồi tối đa F1 (`docs/val-selection.txt`).

| Cấu hình | Ngưỡng (val) | Recall val | Precision val | F1 val |
|---|---:|---:|---:|---:|
| 1 · MobileNetV3 một ảnh | 0.35 | 0.903 | 0.667 | 0.767 |
| 2 · MobileNetV3 một ảnh, train lại với tiêu chí ưu tiên recall | 0.40 | 0.869 | 0.683 | 0.765 |
| 3 · backbone chung, train trên bộ 3 ảnh | 0.25 | 0.856 | 0.706 | **0.774** |

Cấu hình 3 được chọn vì có F1 val cao nhất trong số các cấu hình đạt recall mục tiêu. Tuy vậy, chênh lệch F1 chỉ 0.007–0.009, nhỏ hơn nhiều so với độ dao động của phép đo, nên có thể coi ba cấu hình **gần như ngang nhau**. Việc train trên bộ 3 ảnh không mang lại cải thiện rõ.

Ngoài ra, tôi thử một **tập kiểm tra ngoài hoàn toàn chưa từng thấy**: 1.500 ảnh crash từ `nearcliff/ccd-short` (MIT) và 600 ảnh normal chưa từng được dùng trong `labels.csv` (Apache 2.0). Model, trọng số và ngưỡng giữ nguyên, không chỉnh gì sau khi thấy kết quả. Kết quả: recall 0.419, false-positive rate 0.368 (`docs/external-audit.txt`). Con số thấp này cho thấy mô hình **chuyển miền kém** giữa các bộ dashcam khác nhau; tôi ghi nhận như một giới hạn và không dùng nó để chọn lại cấu hình.

**Sai sót đã phát hiện và sửa.** Bản trước báo test recall 0.886 / precision 0.795 cho cấu hình 3, đo trên 177 "chuỗi 3 frame" (`docs/versions/test-metrics-config3-seq3.txt`). Khi rà lại, tôi phát hiện hai điều:
- ba ảnh ID liên tiếp phần lớn **không cùng một video**;
- mỗi chuỗi luôn gồm 3 ảnh **cùng nhãn**.

Con số đó vì vậy đo một bài toán dễ hơn thực tế (phân loại một nhóm 3 ảnh đã biết là cùng lớp), không phản ánh app. Thêm vào đó, cấu hình 3 được thiết kế sau khi đã thấy kết quả test của cấu hình 1 và 2 (đo theo từng ảnh: recall 0.791 và 0.897, ở `docs/versions/`), và lời văn bản trước còn ngụ ý chọn theo test.

Bản này sửa như sau: chọn lại cấu hình **chỉ theo val**, đổi đơn vị đo về từng ảnh, rồi đo cấu hình đã chọn trên test. Script đo được chạy lại vài lần để tạo ảnh lỗi và kiểm tái tạo, với cùng trọng số và ngưỡng, số không đổi. Con số cũ được giữ lại để đối chiếu và tái tạo được bằng `src/evaluate_final.py --unit seq3`.

**Giới hạn còn lại của việc chọn cấu hình:**
- Cả ba cấu hình đều đã được đo trên cùng tập test này ở các bản trước, kể cả cấu hình 3 theo bộ 3 ảnh. Kết quả test vì vậy có thể hơi lạc quan; muốn khẳng định chắc chắn cần một tập test mới.
- Bản trước chọn ngưỡng của cấu hình 2 và 3 với tiêu chí recall val ≥ 0.90. Khi đo lại theo từng ảnh, tôi dùng 0.85 cho khớp mục tiêu ở mục 1. Thay đổi này diễn ra **sau** khi đã có các kết quả test cũ, và nó ảnh hưởng đến lựa chọn: nếu giữ 0.90, cấu hình 1 với ngưỡng 0.35 sẽ được chọn (bảng đối chiếu trong `docs/val-selection.txt`).

## 7. Hạn chế và bước tiếp

**Hạn chế:**
- App yếu nhất vào ban đêm (recall 0.784) và khi nguy cơ đến từ phía bên.
- App hay báo giả khi bám sát xe đang phanh hoặc khi phố đông xe.
- Cách gán nhãn của dataset không được công bố, và nhiều nhãn không xác nhận được từ ảnh tĩnh.
- Chưa có video thật để đo logic N frame và số báo giả mỗi phút.
- Chuyển miền kém: trên tập ngoài `ccd-short` recall chỉ 0.419, FPR 0.368 (`docs/external-audit.txt`).

**Nếu có thêm một tuần:**
1. Tự quay hoặc tuyển 10–20 clip dashcam có mốc thời gian va chạm, dùng làm test khác miền theo sự kiện (`common.event_metrics` đã có sẵn).
2. Thêm dữ liệu và augmentation cho ảnh đêm.
3. Khi có video thật, thử mô hình temporal có thứ tự (ghép đặc trưng theo thời gian hoặc GRU) và so trên val.

## 8. Cách chạy lại

Chạy từ gốc repo với Python 3.10–3.12. Tôi dùng `python3.12` vì trên máy tôi `python3` là bản 3.14, chưa có PyTorch.

```bash
python3.12 -m venv .venv
# Có GPU NVIDIA:
.venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# Chỉ có CPU (dùng dòng này thay cho dòng trên):
# .venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt

# 1. Dữ liệu (zip ~ vài trăm MB, đặt ngoài Git)
mkdir -p /tmp/kaggle
curl -L -o /tmp/kaggle/crash-or-not.zip \
  "https://www.kaggle.com/api/v1/datasets/download/mdfahimbinamin/car-crash-or-collision-prediction-dataset"
.venv/bin/python src/prepare_data.py --zip /tmp/kaggle/crash-or-not.zip
.venv/bin/python src/check_leakage.py

# 2. Tái tạo đúng số trong báo cáo từ weights đã commit
.venv/bin/python src/select_on_val.py --recall-target 0.85   # chỉ dùng val
.venv/bin/python src/evaluate_final.py                       # đo test với cấu hình đã chốt
.venv/bin/python src/app.py --image-dir data/kaggle/splits/test --max-images 40 --save --no-show
python verify.py

# Tuỳ chọn: kiểm tra ngoài (cần giải nén ccd-short.zip vào /tmp/opencode/kaggle/ccd)
.venv/bin/python src/external_audit.py
```

**Train lại từ đầu (không bắt buộc):** chạy `.venv/bin/python src/train_temporal.py --epochs 6` cho cấu hình 3 (ghi đè `models/collision.pt` và `docs/train-log.csv`), hoặc `src/train.py` cho cấu hình 1 và 2 (ghi vào `models/versions/`). Sau đó chạy lại bước 2. Train lại trên GPU có thể cho số lệch nhẹ do tính không tất định của cuDNN.

**Chạy app với webcam:** `.venv/bin/python src/app.py --source 0`, cần màn hình. Lần đầu lưu demo, `src/privacy.py` tự tải `yolo11n.pt` để làm mờ.

**Vị trí các tệp:**
- trọng số và cấu hình cuối: `models/collision.pt`, `models/config.json`;
- các cấu hình thử nghiệm: `models/versions/`, `docs/versions/`;
- log và số liệu: `docs/train-log.csv`, `docs/val-selection.txt`, `docs/test-metrics.txt`;
- xem lướt nhãn: contact sheet trong `docs/label-review/`; công cụ rà giấu nhãn: `src/blind_review.py`;
- lịch sử phương pháp: `docs/methodology.md`.
