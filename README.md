# BDTQDL Studio

Ứng dụng kéo-thả trực quan hóa dữ liệu & xuất Jupyter Notebook (`.ipynb`) theo giáo trình Biểu diễn trực quan dữ liệu.

## Yêu cầu trên máy mới
- Có sẵn **Python 3.10+** hoặc **Anaconda / Miniconda** (không cần tự tạo `.venv`).
- Nếu máy chưa có sẵn các gói web (`fastapi`, `uvicorn`, `plotly`...), lần chạy đầu cần kết nối mạng để tự cài **chỉ những gói còn thiếu**.

## Cách chạy nhanh trên Windows (1 file duy nhất)
1. Clone hoặc tải ZIP repository về máy rồi giải nén.
2. Mở thư mục dự án và nhấp đúp file **`run_app.bat`**.
   - Script sẽ tự dùng Python / Anaconda có sẵn trên máy (không tạo `.venv`), kiểm tra & cài bổ sung nếu thiếu gói nào, rồi tự mở trình duyệt tại `http://127.0.0.1:8000`.

## Chạy bằng 1 lệnh trên Terminal (Windows / macOS / Linux)
```bash
python launch.py
```
Sau đó truy cập `http://127.0.0.1:8000`.
