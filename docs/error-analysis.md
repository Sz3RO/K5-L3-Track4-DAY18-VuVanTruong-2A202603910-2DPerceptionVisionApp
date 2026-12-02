# Phân tích lỗi trên test (cấu hình cuối)

Tổng chuỗi test 177; TP=101, FP=26, FN=13, TN=37.

1. **FN (sót va chạm)** ở chuỗi 23, ảnh giữa `test/collision/07126.jpg` (bản làm mờ: `docs/error-images/fn_01.jpg`). Nguyên nhân cần kiểm: ban đêm/tối, che khuất, hoặc va chạm chỉ rõ qua chuyển động giữa các frame.
2. **FN (sót va chạm)** ở chuỗi 24, ảnh giữa `test/collision/07127.jpg` (bản làm mờ: `docs/error-images/fn_02.jpg`). Nguyên nhân cần kiểm: ban đêm/tối, che khuất, hoặc va chạm chỉ rõ qua chuyển động giữa các frame.
3. **FP (báo giả)** ở chuỗi 118, ảnh giữa `test/normal/01151.jpg` (bản làm mờ: `docs/error-images/fp_03.jpg`). Nguyên nhân cần kiểm: ban đêm/tối, che khuất, hoặc va chạm chỉ rõ qua chuyển động giữa các frame.
