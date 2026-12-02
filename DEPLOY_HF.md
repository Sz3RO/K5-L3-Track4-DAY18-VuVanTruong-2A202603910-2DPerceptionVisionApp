# Deploy app lên Hugging Face Spaces

App web là `app.py` ở gốc repo. Hướng dẫn này chưa được chạy thử trên Spaces; app mới được kiểm ở máy.

1. Tạo Space tại https://huggingface.co/new-space: SDK **Gradio**, template **Blank**, **Public**, CPU. Space tự tạo `README.md` chứa cấu hình, hãy giữ nguyên file đó.
2. Đăng nhập ở máy. Token cần quyền ghi và không được đưa vào repo.

   ```bash
   .venv/bin/hf auth login
   ```

3. Từ gốc repo, tải lên các file app cần. Thay `TAI_KHOAN/TEN_SPACE`.

   ```bash
   .venv/bin/hf upload TAI_KHOAN/TEN_SPACE . . --repo-type space \
     --include "app.py" --include "requirements.txt" --include "src/*.py" \
     --include "models/collision.pt" --include "models/config.json" \
     --include "docs/demo/alert_01.jpg" --include "docs/demo/alert_05.jpg"
   ```

4. Đợi build xong, mở Space ở cửa sổ ẩn danh, thử một ảnh và một video ngắn.
5. Chỉ khi Space chạy được, thêm vào mục 5 của `REPORT.md`: `Demo online: https://huggingface.co/spaces/TAI_KHOAN/TEN_SPACE`.

`yolo11n.pt` (dùng để làm mờ) tự tải ở lần chạy đầu. Video dài có thể chậm trên CPU vì mỗi frame đều được làm mờ.
