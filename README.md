# SMART PARKING V1.1 – HOG + SVM

Phiên bản tích hợp gọn của V1.0.1 (1.000 ảnh) và phần bổ sung PKLot đa góc (10.000 ảnh). Chỉ có **một file BAT**, **một giao diện Streamlit**, một lựa chọn bộ dữ liệu/mô hình ở thanh bên. Không cần GPU, không có chức năng video hoặc camera trực tiếp.

## 1. Bắt đầu trên Windows

Cài Python 3.11 64-bit (https://www.python.org/downloads/), chọn Python Launcher. Giải nén vào thư mục mới. Bấm đúp **BAT_DAU.bat**:

| Mục | Chức năng |
|---|---|
| 1 | Cài thư viện (thực hiện một lần ở thư mục mới, có mạng) |
| 2 | Nhập 10.000 ảnh và XML từ PKLot gốc |
| 3 | Huấn luyện HOG + SVM mới cho bộ 10.000 ảnh |
| 4 | Mở Streamlit (http://127.0.0.1:8503) |
| 5 | Kiểm thử toàn bộ Test của bộ 10.000 ảnh bằng CMD và lưu kết quả |
| 6 | Kiểm tra bộ 1.000 ảnh và mô hình gốc |
| 7 | Kiểm tra chương trình (unit test) |
| 0 | Thoát |

Dùng mục 1 trước. Sau đó mục 4 mở ứng dụng, chọn bộ dữ liệu ở thanh bên. Nếu chưa có dữ liệu thật, vẫn có thể chọn Mô phỏng để kiểm tra giao diện, hoặc chọn 1.000 ảnh để xem kết quả đã lưu (không phải chạy mới).

## 2. Chuyển dữ liệu cũ sang bản mới

**Không xóa bản cũ trước khi đã chạy thử.** ZIP này hoàn chỉnh về mã nguồn nhưng không kèm bộ ảnh thật nhiều GB. Từ thư mục dự án cũ trên máy, sao chép **nguyên thư mục**, không trộn riêng lẻ ảnh/nhãn:

- Nếu đã có bộ 1.000 ảnh: `du_lieu/pklot_1000` (cả `anh/` và `nhan.json`). Mô hình đã khóa có sẵn trong ZIP; chọn 6 để kiểm tra hash. Không tự đổi nhãn hoặc huấn luyện lại mô hình này.
- Nếu đã nhập bộ 10.000 ảnh: `du_lieu/pklot_10000` (cả `anh/`, `nhan.json` và các thống kê).
- Nếu đã huấn luyện bộ 10.000 ảnh: sao chép thêm nguyên `mo_hinh/pklot_10000` từ bản cũ. Nếu chưa huấn luyện, chọn 3.
- Nếu muốn giữ kết quả tự chạy thêm, sao chép các thư mục kết quả tương ứng dưới `ket_qua/`, không ghi đè kết quả gốc có sẵn.
- Không chép thư mục `.venv` cũ sang đường dẫn mới; tạo lại bằng mục 1.

Bộ 1.000 ảnh và 10.000 ảnh được quản lý riêng, không ghi đè vào nhau. Ảnh mô phỏng và ba bộ mô hình/số liệu gốc vẫn có sẵn trong gói.

## 3. Nhập mới bộ PKLot 10.000 ảnh

1. Tải PKLot gốc từ https://web.inf.ufpr.br/vri/databases/parking-lot-database/ (tệp PKLot.tar.gz, khoảng 4,6 GB; có thể tải trực tiếp từ https://www.inf.ufpr.br/vri/databases/PKLot.tar.gz nếu liên kết hoạt động).
2. Giải nén cả .gz và .tar bằng WinRAR/7-Zip. Chọn thư mục chứa cả ba cây camera cùng ảnh toàn cảnh và XML, không chọn thư mục patches/PKLotSegmented. PKLot gốc có 12.417 ảnh toàn cảnh. Bộ 10.000 ảnh là tập con, có thể trùng bộ 1.000 ảnh đã dùng, không phải nguồn độc lập.
3. Chọn mục 2 trong menu và dán đường dẫn thư mục vừa giải nén. Chương trình chọn đúng 10.000 ảnh nếu đủ cặp hợp lệ, chia tập theo ngày trước khi chọn, đọc tọa độ ROI khác nhau từ XML và tạo `du_lieu/pklot_10000/nhan.json`. Số ảnh các tập theo sức chứa thực tế, không ép 6000/2000/2000 ảnh.
4. Chọn mục 3 để tạo `mo_hinh/pklot_10000/hog_svm.joblib` và các tệp cấu hình. Ngưỡng 0, Gaussian 3×3, StandardScaler, LinearSVC C=0.01; mặc định tối đa 24.000 ROI Train có nhãn cân bằng luân phiên theo camera/lớp để giới hạn RAM. Validation dùng toàn bộ ảnh và ROI có nhãn. Không điều chỉnh dựa trên Test.
5. Chọn mục 4, trên Streamlit chọn **PKLot – 10.000 ảnh (đa góc)**. Chọn camera và ảnh khi phân tích. Kiểm thử hàng loạt có thể chọn một camera hoặc tất cả. Hoặc chọn mục 5 để chạy toàn Test và lưu vào `ket_qua/`.

Nếu ảnh tải ngoài: chọn đúng camera và ảnh tham chiếu để lấy ROI, hoặc nạp/nhập sơ đồ riêng. Chương trình không tự phát hiện góc camera hay ô đỗ xe mới.

Khuyến nghị RAM 16 GB trở lên, khoảng 20 GB dung lượng trống hoặc hơn. Nếu thiếu RAM khi train, dùng CMD tại gốc dự án:

```cmd
set "PYTHONPATH=%CD%;%CD%\ma_nguon\chuong_trinh"
.venv\Scripts\python.exe ma_nguon\chuong_trinh\huan_luyen_10000.py --max-roi-train 12000
```

Mặc định không ghi đè dữ liệu hoặc cấu hình mô hình đã khóa. Muốn làm lại, phải sao lưu rồi chuyển thư mục tương ứng ra ngoài trước.

## 4. Cấu trúc

```text
SMART_PARKING_V1.1/
├── BAT_DAU.bat          Menu duy nhất
├── README.md           Hướng dẫn hiện tại
├── du_lieu/            Ảnh và nhan.json
├── mo_hinh/            Mô hình và cấu hình đã khóa
├── ket_qua/            Kết quả thực nghiệm
├── ma_nguon/           Thuật toán, chương trình, kiểm thử, thư viện
└── tai_lieu/           Báo cáo, notebook Colab, tài liệu và hướng dẫn cũ
```

Tệp .gitignore hỗ trợ Git. Sau cài đặt sẽ có thêm .venv; Python/Streamlit tự tạo cache khi chạy. Các tệp Python ở `ma_nguon/chuong_trinh/`, thuật toán gốc ở `ma_nguon/`. Tài liệu và notebook gốc giữ nguyên nội dung, được gom vào `tai_lieu/` (một số hướng dẫn/đường dẫn trong notebook thuộc bản cũ hoặc có môi trường Colab riêng; **dùng README này để chạy V1.1**).
Các công cụ thử nghiệm cũ (tải 190 ảnh, huấn luyện đối chứng, đóng ZIP 1.000 ảnh) vẫn nằm trong `ma_nguon/chuong_trinh`. Không cần chạy chúng để sử dụng V1.1.
[Report Word](tai_lieu/BAO_CAO_CUOI_KY_XLA_BAI_DO_XE.docx) · [Notebook bảo vệ 1.000 ảnh](tai_lieu/google_colab/BAO_CAO_BAO_VE_XLA_PKLOT_1000.ipynb).

## 5. Số liệu và nguồn

Kết quả 1.000 ảnh đã lưu: Accuracy HOG + SVM 99,16% trên 5.578 lượt ROI có nhãn thuộc 200 ảnh Test UFPR04. Đây là kết quả cũ, không dùng làm kết quả 10.000 ảnh. Kết quả bộ mới chỉ có sau khi huấn luyện và kiểm thử thực tế. Số ROI được chọn huấn luyện được ghi riêng. Đánh giá ba camera đã có trong Train không chứng minh khả năng tổng quát hóa đến camera chưa gặp. Các kết quả đối chứng OpenCV gốc được bảo toàn trong thư mục kết quả và báo cáo nghiên cứu, không hiển thị trong ứng dụng.

PKLot: Almeida et al. (2015), *PKLot – A robust dataset for parking lot classification*, Expert Systems with Applications, 42(11), 4937–4949. [Trang dữ liệu gốc, CC BY 4.0](https://web.inf.ufpr.br/vri/databases/parking-lot-database/). Kiểm tra quyền chia sẻ và ghi nguồn trước khi công khai dữ liệu, ảnh dẫn xuất, báo cáo. Chỉ sử dụng joblib đáng tin cậy.

Bản V1.1 giữ nguyên mã thuật toán cốt lõi và các mô hình/kết quả đã lưu; hợp nhất giao diện, trình khởi chạy và tổ chức thư mục. Kiểm tra cú pháp, đường dẫn, tính toàn vẹn ZIP, mã băm mô hình và một số luồng bằng dữ liệu giả lập; không có tuyên bố đã chạy đủ dataset thật hoặc kiểm thử toàn trình Windows/Streamlit.
