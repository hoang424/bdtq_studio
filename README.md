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

## Các nhóm tính năng chính
1. **Dữ liệu & Bắt bệnh (Ch1, Ch4.1)**: Nạp dữ liệu mẫu (`Titanic`, `Iris`, `IQ`, `Classification_12f_C`) hoặc tải file `.csv`/`.xlsx`; phân loại thang đo & quét lỗi EDA, trực quan, cao chiều kèm nút tạo nhanh Widget gợi ý.
2. **Tiền xử lý EDA (Ch4.1)**: Làm sạch cột thừa/Missing, cắt ngưỡng ngoại lai IQR, biến đổi `Log1p`, `Binning`, `StandardScaler`/`MinMaxScaler`.
3. **Gợi ý & Biểu đồ chuẩn (Ch2–Ch3)**: Gợi ý theo thang đo & Mackinlay, vẽ Phân phối, Tổng số & Tỷ lệ, Xu thế & Hệ cực, Tương quan & Đa biến (bảng màu Okabe-Ito, giới hạn ≤ 5 màu, chống overplotting, Small Multiples).
4. **Giảm chiều dữ liệu (Ch5)**: Chọn lọc thuộc tính (`Variance`, `Corr`, `ANOVA`, `Chi2`, `MI`, `RFE`) và rút trích (`PCA`, `Truncated SVD`, `UMAP`, `LDA`).
5. **Gom cụm mô tả (Ch4.2)**: Trực quan hóa **k-Means Scatter**, **HAC Dendrogram**, và **Silhouette** (kèm biểu đồ Elbow/Silhouette chọn số cụm `k`).
6. **Xuất Notebook (`.ipynb`)**: Mỗi Widget nối dây tương ứng 1 cell gọn sạch, không code thừa, hỗ trợ cả bản sạch và bản kèm sẵn Output.
