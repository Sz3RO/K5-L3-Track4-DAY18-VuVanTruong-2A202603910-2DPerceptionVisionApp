# Deploy demo công khai lên Hugging Face Spaces

Repo đã có sẵn `app.py` ở gốc — đây là entrypoint của Space. Không cần sửa code.

## Chuẩn bị

- Tài khoản Hugging Face: https://huggingface.co/join
- Tạo **Space mới**: https://huggingface.co/new-space
  - SDK: **Gradio**
  - Visibility: **Public**
  - Hardware: CPU basic là đủ (model MobileNetV3 nhẹ).

## Cách deploy từ repo GitHub này

1. Trong Space vừa tạo, mở **Files → Add file → Import from GitHub**.
2. Dán URL repo:
   `https://github.com/Sz3RO/K5-L3-Track4-DAY18-VuVanTruong-2A202603910-2DPerceptionVisionApp`
3. Chọn branch `main`, tick "Import whole repository".
4. Đợi build. `requirements.txt` đã có `gradio`, `torch`, `ultralytics`, v.v.
5. Space sẽ chạy `app.py`. Mở tab **App** để thử ảnh/video.

## Lưu ý

- Trọng số `models/collision.pt` (~3.7 MB) đã được commit, không cần tải thêm.
- `yolo11n.pt` dùng để làm mờ biển số sẽ tự tải lần đầu (~5 MB). Nếu Space chặn tải,
  có thể commit thêm file `yolo11n.pt` vào gốc repo (file này hiện nằm trong `.gitignore`,
  cần bỏ dòng `/yolo11n.pt` khi muốn đính kèm).
- Không được đưa token Hugging Face vào repo. Dùng nút **Settings → Tokens** hoặc lệnh
  `hf auth login` trên máy của bạn.
- Ảnh mẫu trong tab "Ảnh" lấy từ `docs/demo/`, đã làm mờ biển số.

## Sau khi deploy

Thêm link Space vào mục 5 của `REPORT.md`, ví dụ:

```
Demo online: https://huggingface.co/spaces/<tai-khoan>/<ten-space>
```

Rồi commit/push lại repo.
