# Kết quả rà soát toàn bộ nhãn tập test

- Ngày rà: 03/12/2026.
- Phạm vi: **573/573 ảnh test** (collision 292, normal 281).
- Cách làm: tạo 20 contact sheet, mỗi sheet tối đa 30 ảnh theo ID tăng dần, ảnh giữ 260×150 px, làm mờ 62% phần dưới để che biển số; xem bằng mắt từng sheet (`docs/label-review/sheet_01.jpg` … `sheet_20.jpg`, chỉ mục `docs/label-review/index.csv`).
- **Không dùng output của model để tạo hoặc sửa nhãn.** Nhãn gốc lấy từ file annotation của dataset Kaggle (`subject`, `collision`).

## Kết quả

| Hạng mục | Số lượng |
|---|---:|
| Ảnh đã rà | 573 |
| Ảnh collision | 292 |
| Ảnh normal | 281 |
| Giữ nguyên nhãn | 573 |
| Sửa nhãn | 0 |
| Ảnh có ghi chú cần chú ý | 22 |

Không đổi nhãn nào. Lý do chính: nhãn `collision` của BDD100K là **nhãn của sự kiện**, nhiều ảnh trong đó là các frame trước/thời điểm va chạm nên một ảnh tĩnh không đủ bằng chứng để kết luận sai nhãn. Với các ảnh `normal` có xe đi rất gần, cũng không có dấu hiệu va chạm rõ để chuyển lớp. Mọi thay đổi nhãn vì thế đều cần video gốc, không phải dựa vào cảm giác từ ảnh tĩnh.

## Các ảnh có ghi chú (vẫn giữ nhãn gốc)

- `test/collision/00178.jpg` — BDD100K gán nhãn theo sự kiện; một frame tĩnh thường không thể hiện rõ cú chạm. Đêm tối, không thấy dấu hiệu va chạm trong khung hình.
- `test/normal/00206.jpg` — Cảnh giao thông bình thường; không có dấu hiệu va chạm rõ. Xe tải vàng đi rất gần; dễ nhầm nhưng không có va chạm rõ.
- `test/collision/00873.jpg` — BDD100K gán nhãn theo sự kiện; một frame tĩnh thường không thể hiện rõ cú chạm. Đêm, đèn pha chói; không xác nhận được va chạm từ một ảnh.
- `test/collision/01016.jpg` — BDD100K gán nhãn theo sự kiện; một frame tĩnh thường không thể hiện rõ cú chạm. Ngã tư đông, có người đi bộ; không thấy va chạm rõ.
- `test/collision/01255.jpg` — BDD100K gán nhãn theo sự kiện; một frame tĩnh thường không thể hiện rõ cú chạm. Cao tốc ban đêm, chỉ thấy xe phía trước.
- `test/collision/01429.jpg` — BDD100K gán nhãn theo sự kiện; một frame tĩnh thường không thể hiện rõ cú chạm. Xe phía trước có đèn sáng, không thấy cú chạm.
- `test/collision/01433.jpg` — BDD100K gán nhãn theo sự kiện; một frame tĩnh thường không thể hiện rõ cú chạm. Đường tuyết, xe đan xen; không xác nhận được va chạm.
- `test/normal/01467.jpg` — Cảnh giao thông bình thường; không có dấu hiệu va chạm rõ. Bám sát SUV bật đèn phanh; dễ báo giả.
- `test/collision/01713.jpg` — BDD100K gán nhãn theo sự kiện; một frame tĩnh thường không thể hiện rõ cú chạm. Cao tốc tối, không có dấu hiệu va chạm rõ.
- `test/collision/01775.jpg` — BDD100K gán nhãn theo sự kiện; một frame tĩnh thường không thể hiện rõ cú chạm. Phố đêm, nhiều đèn đỏ; không xác nhận được va chạm.
- `test/collision/01854.jpg` — BDD100K gán nhãn theo sự kiện; một frame tĩnh thường không thể hiện rõ cú chạm. Đêm mưa, xe phía trước; không thấy va chạm rõ.
- `test/collision/01856.jpg` — BDD100K gán nhãn theo sự kiện; một frame tĩnh thường không thể hiện rõ cú chạm. Đêm mưa, đường ướt; không xác nhận được va chạm.
- `test/collision/01972.jpg` — BDD100K gán nhãn theo sự kiện; một frame tĩnh thường không thể hiện rõ cú chạm. Đêm, xe phía trước; không thấy cú chạm.
- `test/collision/01976.jpg` — BDD100K gán nhãn theo sự kiện; một frame tĩnh thường không thể hiện rõ cú chạm. Đường tuyết, giao thông bình thường.
- `test/collision/02229.jpg` — BDD100K gán nhãn theo sự kiện; một frame tĩnh thường không thể hiện rõ cú chạm. Xe cộ đông, không thấy va chạm rõ.
- `test/collision/02504.jpg` — BDD100K gán nhãn theo sự kiện; một frame tĩnh thường không thể hiện rõ cú chạm. Cao tốc đêm, không thấy dấu hiệu va chạm.
- `test/normal/06656.jpg` — Cảnh giao thông bình thường; không có dấu hiệu va chạm rõ. Phố đêm đông xe, đèn phanh; dễ báo giả.
- `test/collision/07126.jpg` — BDD100K gán nhãn theo sự kiện; một frame tĩnh thường không thể hiện rõ cú chạm. Đường có tuyết, nhiều xe đậu; không xác nhận được va chạm.
- `test/collision/07127.jpg` — BDD100K gán nhãn theo sự kiện; một frame tĩnh thường không thể hiện rõ cú chạm. Cảnh tuyết tương tự 07126; không thấy cú chạm.
- `test/collision/07128.jpg` — BDD100K gán nhãn theo sự kiện; một frame tĩnh thường không thể hiện rõ cú chạm. Cảnh tuyết tương tự; không xác nhận được va chạm.
- `test/collision/09752.jpg` — BDD100K gán nhãn theo sự kiện; một frame tĩnh thường không thể hiện rõ cú chạm. Đêm, đèn ngược chiều chói; nguy cơ ở cạnh bên.
- `test/collision/09855.jpg` — BDD100K gán nhãn theo sự kiện; một frame tĩnh thường không thể hiện rõ cú chạm. Gần như tối hoàn toàn; nhãn sự kiện không thấy trong ảnh.

## Giới hạn

- Ảnh trong contact sheet đã bị thu nhỏ và làm mờ phần dưới, nên các cú chạm rất nhỏ hoặc nằm thấp trong khung hình có thể không thấy rõ.
- Đây là rà **theo từng ảnh**, không xem được video gốc của BDD100K, nên không thể xác nhận nhãn sự kiện một cách chắc chắn.
- Kết quả chi tiết từng ảnh: `docs/label-review.csv`.
