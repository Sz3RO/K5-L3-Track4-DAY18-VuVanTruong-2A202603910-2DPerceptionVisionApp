# Phân tích lỗi trên test (cấu hình cuối, đo theo từng ảnh)

Tổng 573 ảnh test, ngưỡng 0.25 chốt trên val: TP = 246, FP = 111, FN = 46, TN = 170.
Số liệu: `docs/test-metrics.txt`; dự đoán từng ảnh kèm độ sáng: `docs/test-predictions.csv`.

## Cách chọn ảnh lỗi

`src/evaluate_final.py` tự lấy 2 ca sót (FN) có xác suất thấp nhất và 2 ca báo giả (FP)
có xác suất cao nhất. Đây là những lỗi mô hình "tự tin" nhất, nên dễ thấy nguyên nhân hệ thống.
Ảnh được làm mờ biển số, người và nắp capo trước khi lưu (`src/privacy.py`).
Danh sách lỗi: `docs/error-candidates.csv`.

## Các lỗi

| Ảnh | Loại | Nguồn | p | Độ sáng TB | Nguyên nhân (xem ảnh) |
|---|---|---|---:|---:|---|
| `error-images/fn_01.jpg` | Sót | test/collision/09855.jpg | 0.000 | 11 | Cao tốc ban đêm gần như tối hoàn toàn. Không thấy va chạm trong khung hình, nhiều khả năng là nhãn sự kiện của cả clip. Đây là nhiễu nhãn cộng với thiếu sáng. |
| `error-images/fn_02.jpg` | Sót | test/collision/09752.jpg | 0.000 | 38 | Phố đêm, đèn pha ngược chiều gây chói, một xe áp sát bên phải. Nguy cơ nằm ở cạnh bên và trong vùng tối. |
| `error-images/fp_01.jpg` | Báo giả | test/normal/06656.jpg | 0.999 | 41 | Phố đêm đông xe đứng sát nhau bật đèn phanh, có tuyết. Mô hình nhầm cảnh dày đặc với va chạm. |
| `error-images/fp_02.jpg` | Báo giả | test/normal/01467.jpg | 0.998 | 124 | Ban ngày, bám sát một SUV bật đèn phanh. Mô hình dùng lối tắt "xe gần + đèn phanh". |

## Mẫu lỗi chung

- **Ban đêm:** ảnh tối (độ sáng TB < 70, 249 ảnh) có recall 0.784, ảnh sáng là 0.886. Ba trên bốn lỗi ở trên là cảnh đêm.
- **Lối tắt "xe phía trước rất gần":** gây báo giả khi kẹt xe hoặc bám đuôi.
- **Nhãn sự kiện:** có ảnh nhãn va chạm nhưng không thấy dấu hiệu trong khung hình. Nhãn test đã được rà soát lại; một phần nhiễu do bản chất nhãn sự kiện vẫn còn.
