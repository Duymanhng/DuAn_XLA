# PKLot đa góc camera – gói bổ sung cho Smart Parking V1.0.1

## Nguồn dữ liệu

- Trang chính thức: https://web.inf.ufpr.br/vri/databases/parking-lot-database/
- Liên kết tệp từ trang nguồn: https://www.inf.ufpr.br/vri/databases/PKLot.tar.gz (4,6 GB; chưa xác minh tải thành công trong phiên này).
- Bản gốc 12.417 ảnh toàn cảnh, 1280×720, ba camera, ảnh/XML có tọa độ ô và trạng thái. Giấy phép CC BY 4.0. Nguồn: Almeida et al., *PKLot – A robust dataset for parking lot classification*, Expert Systems with Applications 42(11), 4937–4949, 2015.
- Đây là phần mở rộng cùng nguồn PKLot với tập 1.000 ảnh, có thể trùng ảnh cũ. Không cộng hai kích thước dataset và không gọi kết quả mới là đánh giá độc lập của mô hình 1.000 ảnh.
- Hugging Face có bản khác (12.416 ảnh), nhưng gói nhập này dùng ảnh + XML từ bản gốc, không dùng file patches đã cắt ROI hoặc file Parquet.

## Cài đặt Windows

1. Giữ nguyên bản V1.0.1 đang chạy. Tải PKLot.tar.gz từ trang chính thức, giải nén bằng 7-Zip (có thể cần giải nén .gz rồi .tar). Chọn thư mục chứa toàn bộ cây ảnh/XML của ba camera, không chọn PKLotSegmented.
2. Giải nén ZIP bổ sung và chép toàn bộ các file bên trong vào thư mục gốc SMART_PARKING_V1.0.1 (nơi có CAI_DAT.bat, ma_nguon/). Không thay thế tệp gốc nào. Nếu chưa cài thư viện, chạy CAI_DAT.bat.
3. Chạy NHAP_DATASET_10000.bat, dán đường dẫn thư mục PKLot đã giải nén. Chương trình tạo du_lieu/pklot_10000/anh, nhan.json, danh_sach_chon.json và thong_ke_nhap.json. Cần 10.000 cặp hợp lệ từ cả 3 camera. Chia theo ngày trước khi chọn ảnh, tỉ lệ theo số ảnh thực tế từng tập (xấp xỉ 60/20/20 ngày, không đảm bảo đúng 6000/2000/2000 ảnh). Nếu không đủ, dừng báo lỗi. Thống kê thực tế ghi trong JSON.
4. Chạy HUAN_LUYEN_10000.bat. HOG 8100 đặc trưng, Gaussian 3x3, StandardScaler + LinearSVC C=0.01 và ngưỡng 0, cố định trước kiểm thử. Mặc định lấy tối đa 24.000 ROI Train có nhãn, phân bổ luân phiên theo camera/lớp, seed 42. Không dùng toàn bộ ROI Train vì giới hạn RAM. Validation dùng toàn bộ ảnh/từng ROI có nhãn. Mô hình và danh sách ROI Train được lưu ở mo_hinh/pklot_10000, độc lập với bản cũ.
5. Chạy KHOI_CHAY_10000.bat, mở http://127.0.0.1:8504. Chọn Phân tích một ảnh, Minh họa hoặc Kiểm thử hàng loạt. Chọn camera cụ thể hoặc Tất cả khi kiểm thử. Có thể chọn ảnh và JSON riêng, luôn kiểm tra góc chụp và kích thước. Chọn đúng camera trước khi dùng ROI mẫu. Không hỗ trợ tự nhận diện góc camera.
6. Nếu muốn kiểm thử bằng CMD và lưu kết quả vào ket_qua/, chạy KIEM_THU_10000.bat. Kiểm thử HOG + SVM trên toàn bộ Test, không huấn luyện lại, không ảnh hưởng V1.0.1. Trên giao diện, mục kiểm thử hàng loạt có Accuracy theo camera; kết quả xuất CSV/ZIP chứa camera.
7. Dùng KHOI_CHAY_1000.bat để mở bản 1.000 ảnh cũ (8503), độc lập với bộ mở rộng (8504).

## Lưu ý tài nguyên và khoa học

- Khuyến nghị tối thiểu khoảng 20 GB trống cho dữ liệu nén, giải nén, bản 10.000 ảnh và kết quả; RAM 16 GB hoặc hơn. Không có bảo đảm thời gian vì phụ thuộc SSD, CPU, số ROI. Nếu máy thiếu RAM, có thể mở CMD tại thư mục gốc và gọi:
  .venv\Scripts\python.exe huan_luyen_10000.py --max-roi-train 12000
- Cần lưu báo cáo số ROI Train thực tế và giới hạn lấy mẫu. Không gọi 24.000 ROI là 24.000 ảnh toàn cảnh.
- Một ngày chỉ thuộc một tập, kể cả giữa camera; không dùng Test để chọn C, ngưỡng hoặc tiền xử lý. Đánh giá theo camera xuất hiện trong Train không phải đánh giá camera hoàn toàn chưa gặp.
- Nhãn unknown giữ riêng; ROI không hợp lệ bị loại và được thống kê. Không dùng 99,16% của V1.0.1 làm số liệu bộ mới. Không tự khẳng định bộ mới chính xác hơn.
- Mô hình và kết quả cũ không bị sửa; script không tự ghi đè manifest hoặc cấu hình mô hình đã khóa. Nếu muốn huấn luyện lại cần sao lưu và chuyển thư mục mo_hinh/pklot_10000 ra ngoài trước, không đổi hash để bỏ qua kiểm tra.
- Gói chỉ gồm script bổ sung, không kèm ảnh/XML 4,6 GB hoặc mô hình 10k đã huấn luyện. Đã kiểm tra cú pháp và logic chia/chọn mẫu bằng dữ liệu giả lập; chưa chạy toàn bộ dữ liệu thật hoặc kiểm thử Streamlit trực tiếp.
