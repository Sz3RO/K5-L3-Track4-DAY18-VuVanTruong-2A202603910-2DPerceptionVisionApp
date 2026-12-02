# Tiến trình phương pháp và bằng chứng

File này tóm tắt trình tự thay đổi để người chấm đối chiếu. Mọi con số đều có file nguồn
và lệnh tái tạo; xem mục 6 của `REPORT.md` để biết chi tiết so sánh ba cấu hình.

| Commit | Nội dung | Đơn vị đo | Test có được dùng để chọn không? |
|---|---|---|---|
| `2cc8e21` | Khung pipeline tự quay (bỏ) | — | — |
| `c9b6de2` | Model một ảnh, ngưỡng 0.45 tối đa F1 | từng ảnh | Không; ngưỡng chọn trên val. Kết quả test 0.791, lưu ở `docs/versions/`. |
| `79f98e0` | (1) đổi tiêu chí ưu recall → ngưỡng 0.30; (2) thử ghép 3 ảnh | (2) đo nhầm thành "chuỗi 3 ảnh" | Cả hai cấu hình được chọn trên val; kết quả 0.897 và 0.886 được giữ để đối chiếu. |
| `9cca40e` | Sửa đơn vị đo về từng ảnh; chạy `src/select_on_val.py` rồi `src/evaluate_final.py` | từng ảnh | **Không.** Cấu hình và ngưỡng do `select_on_val.py` quyết định chỉ từ 612 ảnh val; test đo đúng một lượt → recall 0.842. |
| `c6ae7a0` | Rà 573/573 nhãn test | — | Không dùng output model; `docs/label-review.csv`. |
| `6a0c54a` | Kiểm trùng/gần trùng | — | `docs/duplicate-check.txt`. |
| `992c983` | App Gradio công khai | — | Không đổi model hay số liệu. |

## Điểm cần nói rõ

- Cấu hình 3 (backbone dùng chung cho 3 ảnh) được **thiết kế sau khi** đọc kết quả test của
  hai cấu hình đầu. Đây là hạn chế đã ghi trong mục 6. Để sửa, bản `9cca40e` **không dùng**
  lựa chọn theo test nữa: `src/select_on_val.py` so sánh cả ba cấu hình trên val theo một tiêu
  chí duy nhất (recall ≥ 0.85 rồi tối đa F1), ghi `docs/val-selection.txt`, rồi test mới được đo.
- Con số cũ đo theo "chuỗi 3 ảnh cùng lớp" (0.886) **đã bị rút lui** vì đơn vị đó dễ hơn
  bài toán app thật. File cũ vẫn được giữ để đối chiếu và tái tạo bằng
  `python src/evaluate_final.py --unit seq3`.

## Lệnh tái tạo số liệu cuối

```bash
.venv/bin/python src/select_on_val.py --recall-target 0.85
.venv/bin/python src/evaluate_final.py
python3 verify.py
```

Ba lệnh trên không đọc test để chọn cấu hình; lệnh thứ hai chỉ đo sau khi `config.json`
đã chốt. Kết quả khớp 100% với `docs/val-selection.txt`, `docs/test-metrics.txt`.
