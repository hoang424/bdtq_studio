# BDTQDL Studio

Ứng dụng kéo-thả trực quan hóa dữ liệu & xuất Jupyter Notebook (`.ipynb`) theo giáo trình Biểu diễn trực quan dữ liệu.

## Yêu cầu trên máy mới
- **Python 3.10 trở lên** (khi cài trên Windows nhớ tích chọn **Add Python to PATH**).
- Kết nối mạng ở **lần chạy đầu tiên** để tự động cài các thư viện trong `requirements.txt` (sau khi cài xong có thể chạy offline).

## Cách chạy nhanh trên Windows
1. Clone hoặc tải ZIP repository về máy rồi giải nén.
2. Mở thư mục dự án và nhấp đúp file **`run_app.bat`**.
3. Lần đầu chạy sẽ tự tạo `.venv` và cài thư viện (khoảng 1–3 phút), sau đó tự mở trình duyệt tại `http://127.0.0.1:8000`.

## Chạy thủ công (macOS / Linux / Terminal)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Sau đó truy cập `http://127.0.0.1:8000`.
