# Đăng SMART PARKING V1.0 lên GitHub

## Chuẩn bị

Giải nén `SMART_PARKING_V1.0.zip`. Đăng **nội dung bên trong** thư mục SMART_PARKING_V1.0, không chỉ đăng nguyên tệp ZIP. README.md phải nằm ở gốc repository (kho mã nguồn). Kiểm tra báo cáo/notebook/hình ảnh không chứa thông tin cá nhân không muốn chia sẻ. Kiểm tra quyền sử dụng dữ liệu PKLot trước khi công khai. Khuyến nghị kho Private (riêng tư) và mời giảng viên, thành viên theo tài khoản được xác nhận. Không đăng .venv, cache, mật khẩu, token, ảnh gốc dung lượng lớn. Tệp .gitignore đã loại các thư mục lớn khi dùng Git, nhưng không tự loại khi kéo thả thủ công.

## Đăng bằng trình duyệt (không cần Git)

1. Đăng nhập https://github.com/new .
2. Repository name: `Smart-Parking-XLA-HNUE`; Description: `Fixed-camera parking occupancy recognition using OpenCV and HOG + SVM`.
3. Chọn Private; nếu giảng viên yêu cầu public thì chỉ chuyển sau khi rà soát quyền chia sẻ và thông tin cá nhân. Không chọn tạo README, .gitignore hay giấy phép mặc định vì gói đã có README và .gitignore.
4. Create repository (tạo kho). Chọn liên kết uploading an existing file (tải tệp hiện có), hoặc Add file → Upload files.
5. Mở thư mục V1.0 đã giải nén; chọn toàn bộ tệp và thư mục cần chia sẻ bên trong (không chọn .venv hoặc PKLot gốc nếu đã ghép). Kéo thả vào GitHub. Kiểm tra cây thư mục và README ở gốc. Nếu .gitignore bị ẩn, bật hiển thị tệp ẩn hoặc dùng Git ở bước dưới.
6. Commit changes (lưu thay đổi), thông điệp `Release Smart Parking V1.0`.
7. Settings → Collaborators (cộng tác viên) → Add people; mời đúng tài khoản của thầy và hai bạn. Kiểm tra họ đã nhận lời mời.

Giới hạn tải qua trình duyệt 25 MiB/tệp theo [GitHub Docs](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository). Gói nhẹ không chứa tệp riêng lẻ vượt giới hạn này.

## Phương án Git (tùy chọn)

Sau khi tạo kho rỗng, mở CMD tại thư mục V1.0; cài Git nếu chưa có. Thay TEN_TAI_KHOAN bằng tài khoản thực của mình, không dùng mật khẩu/token trong lệnh.

```cmd
git init
git add .
git status
git commit -m "Release Smart Parking V1.0"
git branch -M main
git remote add origin https://github.com/TEN_TAI_KHOAN/Smart-Parking-XLA-HNUE.git
git push -u origin main
```

Xem `git status` trước khi commit, xác nhận không có dữ liệu riêng hoặc lớn. Đăng nhập qua phương thức xác thực chính thức nếu Git yêu cầu. Không thực hiện cả hai cách nếu đã đăng cùng nội dung lên kho; tránh tạo lịch sử xung đột.

## Gói đầy đủ dành cho chấm điểm

Chạy `TAO_ZIP_DAY_DU.bat`, chọn thư mục pklot_1000 gốc. Tải ZIP đầy đủ lên Google Drive (hoặc Releases nếu phù hợp kích thước, quyền chia sẻ). Giới hạn quyền truy cập cho nhóm và giảng viên nếu chưa xác minh quyền công khai dữ liệu. Thêm đường dẫn thật vào README sau khi tải xong; không dùng đường dẫn giả. Ghi rõ đây là bộ dữ liệu đúng manifest đã khóa, không yêu cầu huấn luyện lại.

## Kiểm tra sau khi đăng

- README hiển thị ảnh và các liên kết tương đối; thử Code → Download ZIP.
- Giải nén sang thư mục mới, chạy CAI_DAT.bat và KHOI_CHAY_1000.bat. Xem trang giới thiệu, minh họa với mô phỏng, kết quả đã lưu.
- Ghép dữ liệu thật, kiểm tra bằng KIEM_TRA_DATASET_1000.bat, chạy Test 200 ảnh. Đối chiếu 99,16%, 5.531/5.578 ô đúng và 158/184 ảnh đủ nhãn đúng toàn bãi.
- Gửi link kho GitHub thật và link dữ liệu (đã cấp quyền) cho thầy; thử quyền truy cập từ tài khoản được mời.

Tài liệu chính thức: https://docs.github.com/en/repositories/creating-and-managing-repositories/creating-a-new-repository ; https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/repository-access-and-collaboration/inviting-collaborators-to-a-personal-repository
