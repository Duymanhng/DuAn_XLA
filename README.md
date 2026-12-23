# 🅿️ SMART PARKING V1.1 – HOG + SVM

Hệ thống nhận diện trạng thái chỗ đỗ xe (**Trống / Có xe / Chưa chắc chắn**) từ camera cố định bằng thuật toán **HOG + SVM** thuần CPU (không cần GPU), hỗ trợ cả bộ **PKLot 1.000 ảnh (UFPR04)** và **PKLot 10.000 ảnh đa góc (`PUCPR`, `UFPR04`, `UFPR05`)** trên một giao diện **Streamlit (Light & Clean UI)** duy nhất.

---

## 👥 Phân công thực hiện

| Thành viên | Vai trò chính | Thành phần phụ trách |
| :--- | :--- | :--- |
| **Mạnh** | Xử lý ảnh, chuẩn bị dữ liệu ROI & hoàn thiện giao diện sau cùng | `xu_ly_anh.py`, `du_lieu.py`, các script nhập/kiểm tra dữ liệu; hoàn thiện giao diện Streamlit (`app.py`, `giao_dien.py`, `trang_bao_cao.py`, `.streamlit/config.toml`) và đồng kiểm thử kết quả cuối cùng với Tuấn |
| **Hưng** | Huấn luyện & tối ưu mô hình HOG + SVM, xây dựng notebook | `mo_hinh.py`, `huan_luyen.py`, `huan_luyen_10000.py`, thư mục mô hình `mo_hinh/` và các notebook `tai_lieu/google_colab/*.ipynb` |
| **Tuấn** | Kiểm thử, đánh giá, tích hợp hệ thống & báo cáo kết quả | `danh_gia.py`, `kiem_thu.py`, `xu_ly_hang_loat.py`, `giao_dien_hang_loat.py`, `ma_nguon/kiem_thu/*`, `BAT_DAU.bat`, `requirements.txt`, `ket_qua/` |

---

## ✨ Điểm nổi bật

- **Thuật toán tối ưu (HOG + SVM)**: Trích xuất HOG `64×64` trên không gian màu **HSV (S + V)** với mở rộng lề ROI `+15%`, kết hợp `StandardScaler → PCA(256) → SVC (kernel RBF, C=3.0)` và hiệu chỉnh ngưỡng quyết định theo từng camera trên Validation.
- **Giao diện trực quan**: Thẻ KPI nổi bật, hiển thị song song **Ảnh gốc – Ảnh kết quả**, biểu đồ so sánh độ chính xác theo từng góc quay camera và hỗ trợ xuất PNG / CSV / ZIP.
- **Chạy gọn trên Windows**: Chỉ 1 tệp khởi chạy `BAT_DAU.bat`, chạy hoàn toàn trên CPU.

---

## 📊 Kết quả thực nghiệm (Tập Test độc lập)

| Bộ dữ liệu | Số ô Test | Accuracy | Macro F1 | Đúng TB theo ảnh | MAE chỗ trống |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PKLot 1.000 ảnh** (UFPR04) | 5.578 | **99,16%** | 98,91% | 99,15% | 0,190 ô |
| **PKLot 10.000 ảnh** (3 camera, sau tối ưu) | 125.604 | **99,73%** | **99,73%** | **99,69%** | **0,148 ô** |

- **Theo từng camera (10.000 ảnh Test)**: `PUCPR` **99,81%** · `UFPR04` **99,79%** · `UFPR05` **99,30%**.
- **Theo thời tiết (10.000 ảnh Test)**: Nhiều mây **99,96%** · Mưa **99,90%** · Nắng **99,58%**.

---

## 🚀 Cài đặt & chạy nhanh (Windows)

Yêu cầu **Python 3.11 (64-bit)**. Tải dự án về và bấm đúp **`BAT_DAU.bat`**:

| Mục | Chức năng |
| :---: | :--- |
| `1` | Cài đặt môi trường `.venv` và thư viện (chạy lần đầu) |
| `2` | Nhập bộ PKLot 10.000 ảnh & XML từ dữ liệu gốc |
| `3` | Huấn luyện mô hình HOG + SVM cho bộ 10.000 ảnh |
| `4` | Mở giao diện web Streamlit (`http://127.0.0.1:8503`) |
| `5` | Kiểm thử toàn bộ tập Test 10.000 ảnh qua CMD |
| `6` | Kiểm tra tính toàn vẹn dữ liệu & mô hình 1.000 ảnh |
| `7` | Chạy kiểm thử đơn vị (`unittest`) |

> **Lưu ý dữ liệu**: Repository không kèm bộ ảnh gốc dung lượng lớn (`du_lieu/pklot_1000/`, `du_lieu/pklot_10000/`). Sao chép nguyên thư mục `du_lieu/` vào dự án (hoặc dùng mục `2`), sau đó chọn mục `1` → `4` để sử dụng. Nếu chưa có ảnh thật, có thể chọn chế độ **Mô phỏng** trên thanh bên để trải nghiệm giao diện.

---

## 📁 Cấu trúc thư mục

```text
SMART_PARKING_V1.1/
├── BAT_DAU.bat          # Menu khởi chạy duy nhất
├── README.md            # Tài liệu hướng dẫn
├── .streamlit/          # Cấu hình giao diện Light & Clean
├── ma_nguon/            # Xử lý ảnh/ROI, mô hình HOG+SVM, Streamlit & unit tests
├── mo_hinh/             # Mô hình đã huấn luyện (.joblib) và cấu hình khóa
├── ket_qua/             # Kết quả thực nghiệm (CSV, JSON, biểu đồ)
├── du_lieu/             # Ảnh & nhãn ROI (tự nạp, không đẩy lên Git)
└── tai_lieu/            # Báo cáo, notebook Colab & hình minh họa
```

---

## 📚 Nguồn dữ liệu

- **PKLot Dataset**: Almeida et al. (2015), *PKLot – A robust dataset for parking lot classification*, Expert Systems with Applications, 42(11), 4937–4949. ([Trang dữ liệu gốc, CC BY 4.0](https://web.inf.ufpr.br/vri/databases/parking-lot-database/))
