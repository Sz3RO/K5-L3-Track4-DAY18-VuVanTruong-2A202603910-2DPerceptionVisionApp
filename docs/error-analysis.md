# Phân tích lỗi trên test

Tổng ảnh test 573; TP=231, FP=93, FN=61, TN=188.

1. **FN (sót va chạm)**: ảnh gốc `test/collision/00178.jpg` (bản đã làm mờ biển số: `docs/error-images/fn_01.jpg`). Nguyên nhân cần kiểm: ảnh chụp ban đêm/tối, vật bị che, hoặc tín hiệu va chạm chỉ rõ qua vài frame liên tiếp nên một ảnh tĩnh không thể hiện sự kiện.
2. **FN (sót va chạm)**: ảnh gốc `test/collision/02504.jpg` (bản đã làm mờ biển số: `docs/error-images/fn_02.jpg`). Nguyên nhân cần kiểm: ảnh chụp ban đêm/tối, vật bị che, hoặc tín hiệu va chạm chỉ rõ qua vài frame liên tiếp nên một ảnh tĩnh không thể hiện sự kiện.
3. **FP (báo giả)**: ảnh gốc `test/normal/00206.jpg` (bản đã làm mờ biển số: `docs/error-images/fp_03.jpg`). Nguyên nhân cần kiểm: ảnh chụp ban đêm/tối, vật bị che, hoặc tín hiệu va chạm chỉ rõ qua vài frame liên tiếp nên một ảnh tĩnh không thể hiện sự kiện.
