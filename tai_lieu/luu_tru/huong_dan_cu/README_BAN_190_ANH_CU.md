# Bãi đỗ xe thông minh – Xử lí ảnh số

Ứng dụng **phân loại trạng thái từng ô đỗ đã biết vị trí** trên ảnh tĩnh của camera cố định. Không nhận dạng biển số, danh tính người hoặc phân loại loại xe. Không cần YOLO, GPU hoặc huấn luyện mạng nơ-ron. Hướng chính: OpenCV + HOG + SVM; đối chứng: ngưỡng trên đặc trưng ảnh OpenCV.

## Chạy trên Windows 10/11

1. Giải nén ZIP vào thư mục riêng, ví dụ `D:\XLA\DU_AN_BAI_DO_XE`. Giữ nguyên cấu trúc. Dùng Python 3.11 64-bit (có thể dùng bản 3.11.9 đã cài).
2. Chạy `CAI_DAT.bat`, sau đó `KIEM_TRA_NHANH.bat`. Nếu Windows hỏi quyền chạy tệp, kiểm tra nội dung tệp BAT bằng Notepad trước; chỉ chạy tệp tin cậy.
3. Chạy `KHOI_CHAY.bat`. Mặc định chọn **Mô phỏng** nếu chưa có mô hình PKLot. Chọn Validation, chọn ảnh, nhấn Phân tích bãi đỗ. 36 ảnh hình học và mô hình demo đã đóng gói; không dùng chúng để báo cáo độ chính xác thực tế. Đóng CMD bằng Ctrl+C khi muốn dừng ứng dụng.
4. Chạy `TAI_DU_LIEU.bat`. Tải metadata Voxel51/PKLot (~267 MB), chọn 100 ảnh Train, 40 Validation, 50 Test (tối đa; nếu nguồn không đủ sẽ báo số thực tế), mặc định camera UFPR04. Chia theo ngày, seed 42 trước khi cắt ROI. Ảnh tải chọn lọc, lưu `du_lieu/pklot/nhan.json` và danh sách ảnh. Nếu có lỗi mạng, chạy lại; KHÔNG tắt SSL. Xem phương án nhập PKLot gốc bên dưới.
5. Chạy `HUAN_LUYEN.bat`. So sánh OpenCV (ngưỡng mật độ biên + độ lệch chuẩn) và HOG + LinearSVC với ảnh gốc, CLAHE, Gaussian. Chọn tham số bằng Validation. Cấu hình ghi vào `mo_hinh/pklot/cau_hinh.json`. Xem `so_sanh_validation.csv` trước khi quyết định kiểm thử. Nếu Accuracy/Macro F1 không đạt 90%, kiểm tra ảnh/nhãn và lỗi theo ngày; không chỉnh tham số theo tập Test. Không có đảm bảo đạt 90–95%.
6. Sau khi chốt cấu hình, chạy `KIEM_THU.bat`. Không chạy lại để lựa chọn tham số. Kết quả tại `ket_qua/pklot_test_...`, gồm `tong_hop.csv`, `tong_hop.json`, `chi_tiet.csv`, biểu đồ, tối đa 8 ảnh đối chiếu mỗi phương pháp. Các tệp nhỏ, có thể nén gửi. Chỉ báo kết quả đo thật.
7. Chạy `KHOI_CHAY.bat`, chọn PKLot, chọn phương pháp và ảnh. Không cần Internet khi đã có đủ dữ liệu và mô hình. `THU_MO_PHONG.bat` chỉ huấn luyện/kiểm thử lại dữ liệu mô phỏng.

## Nếu nguồn tải chọn lọc lỗi

Nguồn chính thức: https://web.inf.ufpr.br/vri/databases/parking-lot-database/ (PKLot.tar.gz khoảng 4.6 GB, CC BY 4.0). Tải bằng trình duyệt từ trang tác giả, giải nén cả ảnh và XML vào ổ còn đủ dung lượng. Bản sao lưu gốc: https://huggingface.co/datasets/teenygrad/pklot (nguồn bên thứ ba; kiểm tra giấy phép và nguồn trước khi tải). Không cần tải các crop rời nếu đã có ảnh toàn cảnh + XML. Mở CMD **trong DU_AN_BAI_DO_XE**, chạy:

```cmd
.venv\Scripts\python.exe tai_du_lieu.py --thu-muc "D:\PKLot" --camera UFPR04
```

Thay đường dẫn theo máy. Nếu bộ `du_lieu/pklot/nhan.json` đã tồn tại, công cụ không ghi đè; dùng thư mục khác với `--out` để thử một bộ riêng, hoặc sao lưu nguyên bộ cũ trước khi chuẩn bị lại. Khi dùng `--out` khác, truyền `--nhan <đường dẫn nhan.json>` cho huan_luyen.py và kiem_thu.py, và dùng thư mục model riêng bằng `--out` khi train, `--model-dir` khi test. GUI mặc định chỉ đọc `du_lieu/pklot` và `du_lieu/mo_phong`.

## Ảnh của người dùng

Chọn **Ảnh tải từ máy**, cùng camera/góc và kích thước với sơ đồ. Có thể tải sơ đồ JSON mẫu, chỉnh đa giác `poly` từng ô, hoặc nhập dòng `A01,x1,y1,x2,y2,x3,y3,x4,y4`. Ảnh khác góc không thể dùng lại sơ đồ một cách tự động. Chương trình không tự tìm các vạch đỗ. Kiểm tra trực quan sơ đồ trước khi phân tích. Mô hình PKLot chưa được xác nhận trên camera khác; cần gán nhãn và kiểm thử riêng. Đừng dùng mô hình mô phỏng với ảnh thật.

Biên không chắc chắn trong giao diện là khoảng cách tới ngưỡng quyết định, **không phải xác suất**. Mặc định 0, như lần kiểm thử. Khi >0, một số ô báo vàng; không tính chúng là trống. Không được so sánh điểm SVM với điểm OpenCV trực tiếp.

## Chỉ số

- Accuracy = số ô đúng / số ô có nhãn. Ô báo không chắc chắn tính là chưa đúng; nhãn gốc không rõ loại khỏi mẫu số có ghi nhận.
- Precision, Recall, F1 cho lớp có xe. Macro F1 trung bình F1 lớp có xe và trống. False-free rate = số ô có xe bị báo trống / số ô có xe thật.
- MAE chỗ trống = trung bình sai số tuyệt đối số ô trống trên ảnh có đủ nhãn. Exact count = đúng tổng chỗ trống. Exact slots = đúng từng ô trên ảnh có đủ nhãn. Exact count không đồng nghĩa exact slots.
- Coverage = tỷ lệ ô có nhãn được đưa ra dự đoán dứt khoát. Test mặc định biên 0, chưa sử dụng cơ chế từ chối. Ảnh có ô không rõ nhãn không tính chỉ số toàn ảnh; ghi số ảnh đủ nhãn riêng.
- Thời gian xử lý tính không gồm tải ảnh và nạp mô hình. Không suy ra tốc độ máy khác.

## Tình trạng bàn giao

- Đã chạy 12/12 unit test; train/validation/test trên 36 ảnh **mô phỏng** (20/8/8 ảnh, 12 ô mỗi ảnh), kết quả chức năng ở `ket_qua/mo_phong_test_...`. Kết quả mô phỏng không chứng minh chất lượng PKLot.
- Chưa tải được PKLot trong môi trường tạo gói (không truy cập máy chủ dữ liệu). Trình tải chọn lọc xây dựng theo tài liệu schema của Voxel51; chưa xác minh trực tiếp toàn bộ metadata/URL ảnh. Có chế độ nhập XML gốc, đã kiểm tra parser với fixture. Chưa chạy Streamlit thực tế tại môi trường này vì thiếu thư viện. Cần chạy trên máy người dùng.
- Không có trọng số mô hình ảnh thật trong ZIP. Mô hình PKLot được tạo bởi `HUAN_LUYEN.bat`. Mục tiêu ≥90% theo ô chỉ là tiêu chí nghiệm thu. Không thay đổi tập Test hoặc chọn bỏ ảnh sai để đạt mục tiêu. MobileNetV3 và CNRPark+EXT để giai đoạn mở rộng sau, chưa tích hợp.
- Chỉ nạp tệp joblib được tạo từ chính dự án, không nạp model tải từ nguồn không tin cậy. Dữ liệu ảnh dùng cho mục đích học tập; không thu thập danh tính. Không đưa ảnh cá nhân lên dịch vụ công cộng nếu không có quyền.

## Nguồn và giấy phép dữ liệu

Almeida, P. R. L. et al. (2015), PKLot – A robust dataset for parking lot classification, Expert Systems with Applications 42(11), 4937–4949. https://web.inf.ufpr.br/vri/databases/parking-lot-database/ (CC BY 4.0). Bản phân phối chọn lọc: https://huggingface.co/datasets/Voxel51/PKLot (cùng nguồn, metadata polygon chuẩn hóa). Giữ ghi công khi sử dụng. HOG/SVM: https://docs.opencv.org/4.x/d5/d33/structcv_1_1HOGDescriptor.html và https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html. Phần mở rộng nghiên cứu: https://cnrpark.it/ (chưa tích hợp). Thuật toán lọc Gaussian, tăng tương phản, gradient, hình thái học, phân đoạn và biến đổi phối cảnh vận dụng kiến thức XLA; HOG/SVM là kiến thức bổ sung. Xem `tai_lieu/`.
