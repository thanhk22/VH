> Tài liệu lịch sử về pipeline Stage 1 trong VH-main. Pipeline T64 và kết quả kiểm tra mới được ghi tại [README](../README.md).

# Biên bản kiểm thử bản bàn giao

## Những gì đã chạy

Môi trường Linux x86_64, Python 3.11.18, CPU. Đã chạy `python -m pytest -q` với các phụ thuộc mô hình và SMBus có mặt. **14 passed, 0 skipped, 5 warnings**. Các cảnh báo đến từ TypedStorage, torch.meshgrid và pkg_resources của bộ thư viện AI cũ. `python -m pip check` trên môi trường này không báo phụ thuộc hỏng.

| Phép kiểm | Bằng chứng |
|---|---|
| Tính toàn vẹn checkpoint | SHA-256 khớp cho ba file được sao nguyên byte từ ZIP |
| Detector và pose | Đối chiếu tên, shape và giá trị từng tham số sau khi nạp với state_dict gốc. RTMDet có 359 tensor tham số và RTMPose có 119; cả hai có tập khóa state_dict đầy đủ |
| Bộ phân loại thật | load_state_dict strict thành công. Tiền xử lý trả float32 [1,64,277]; mạng xuất logits [1,2]. Test kiểm xác suất hữu hạn |
| Toàn bộ luồng video | Ảnh grace_hopper.jpg đi kèm Matplotlib, lặp 17 khung trong preflight. Track ID 1, 17 keypoint, Normal với confidence khoảng 0,97085. Thử thêm khung trống rồi 18 khung chứa người trong pytest. Đây là thử giao tiếp module trên cùng một ảnh; chưa đánh giá ngã thật hay ID khi nhiều người giao nhau |
| Theo track và ngưỡng | Hai ID nhận buffer tách biệt; kiểm stride, warm-up, ngưỡng thay đổi, zero/shape sai và dọn buffer |
| MAX30100 | Bus thử kiểm cấu hình, địa chỉ, byte order IR/đỏ, con trỏ FIFO quay vòng, phát hiện overflow và shutdown. Sóng thử có tần số đã biết cho gần 75 BPM; tín hiệu phẳng, bão hòa hoặc rút ngón tay trả dữ liệu thiếu. Phép thử dùng tín hiệu kiểm thử, chưa hiệu chuẩn thiết bị |
| Ngưỡng và cảnh báo | Kiểm nền ổn định, thay đổi đột ngột, ngắt đoạn, thời gian xác nhận, sự kiện đồng thời, xác nhận, tái kích hoạt, transaction không tạo trùng khi ghi cạnh tranh |
| SMTP | Giả lập lỗi truyền, retry sau khởi động lại Store, bảo toàn Message-ID, chỉ có một bản ghi mỗi sự kiện. Chưa gửi thư qua hộp thư thật |
| Servo | Giữ ID khi có người thứ hai, mất dấu/nhận lại, dead zone, giới hạn góc/tốc độ và dừng xoay khi đỏ |
| Tài khoản, API, Socket.IO | Đăng ký bằng mã mời, hash mật khẩu, cập nhật hồ sơ, chặn truy cập ẩn danh, yêu cầu CSRF, ngăn người xem ghi cấu hình/xác nhận, đăng xuất vô hiệu hóa cookie cũ |
| Worker | Chạy đồng thời các worker mô phỏng, có JPEG và chỉ số, đỏ ưu tiên còi và làm servo tạm dừng; dừng sạch. Webcam live lỗi không chuyển sang hình mô phỏng |
| Dashboard | Chạy Gunicorn một process, mở Chromium thật, đăng ký/đăng nhập, nhận Socket.IO, giải mã frame, vẽ biểu đồ, tắt skeleton, lưu ngưỡng 0,62 và đọc ngược API. Kiểm kích thước 1100×800 và 390×844; không tràn ngang sau khi responsive layout ổn định, không có lỗi JavaScript chưa xử lý |

Phiên bản phần mềm đã thử gồm torch 2.1.0+cpu, torchvision 0.16.0+cpu, mmcv 2.1.0 có CPU ops, mmengine 0.10.7, mmdet 3.3.0, mmpose 1.3.2, numpy 1.26.4, scipy 1.15.3, lap 0.5.12, opencv-python 4.11.0.86, Flask 3.1.3, Flask-Login 0.6.3, Flask-WTF 1.3.0 và Flask-SocketIO 5.7.2. Kiểm tra danh mục bản phát hành cho thấy PyPI có wheel CPython 3.11/aarch64 của torch 2.1.0, torchvision 0.16.0 và lap 0.5.12 cùng wheel ABI3/aarch64 của OpenCV. xtcocotools 1.14.3 và MMCV 2.1.0 có source distribution. Cài/biên dịch trên Pi vẫn phải kiểm tra với phiên bản OS và toolchain cụ thể.

## Những gì cần nghiệm thu tại nơi lắp

| Hạng mục | Phép thử và kết quả cần ghi |
|---|---|
| Pi, điện và cơ khí | Xác minh model Pi, RAM, phiên bản OS/Python, chân vật lý, điện áp trên breakout, mass chung, nguồn servo khi có tải. Quan sát độ rung, chiều quay, góc không vướng dây webcam. GPIO Zero báo góc lệnh; vị trí thực của servo chưa có encoder phản hồi |
| Trạng thái thiết bị | Chạy preflight cả --models, --image và --devices. Tháo/cắm lại webcam và cảm biến; xác nhận thiết bị mất kết nối hiện đúng, webcam phục hồi, không hiện số đo giả hoặc tiếp tục hạ cảnh báo do mất hình |
| Đo nhịp tim/SpO₂ | Kiểm độ tiếp xúc, vị trí đo, ảnh hưởng chuyển động và hiệu chuẩn bằng quy trình phù hợp. So sánh với phép đo tham chiếu được kiểm định trong điều kiện an toàn. Chưa đo sai số trên người hoặc xác lập ngưỡng cảnh báo lâm sàng |
| Nhận diện | Dùng video có nhãn và đồng ý sử dụng, gồm đứng/ngồi/nằm, che khuất, nhiều người, các trường hợp ngã thực đã được ghi lại hợp pháp. Đo TP/FP/FN, thời gian tới báo động, tỷ lệ báo sai và mất track. Không yêu cầu người cao tuổi diễn lại té ngã |
| Còi, email và xác nhận | Kiểm âm liên tục/ngắt quãng, thứ tự ưu tiên đỏ/cam, thay đổi sau xác nhận. Dùng hộp thư kiểm thử được phép, ngắt/khôi phục mạng và kiểm tra Inbox/Spam cùng Message-ID |
| Tải lâu dài | Ghi FPS hiển thị, độ trễ từ khung đến cảnh báo, nhiệt, RAM, tải CPU, overflow FIFO, jitter PWM và lỗi USB trên Pi với số người xem/đối tượng thực tế. Kiểm tra màn hình khi mất mạng. Tinh chỉnh AI_THREADS, camera/FPS và cơ khí dựa trên kết quả |
| Ranh giới sử dụng | Đây là nguyên mẫu giám sát có người xác minh. Chưa đo hiệu năng lâm sàng, tỷ lệ bỏ sót, hoặc thời gian đáp ứng bảo đảm. Sự kiện không đến được người thân nếu để trống địa chỉ nhận, SMTP cấu hình sai hoặc thiết bị mất điện |

Các lệnh kiểm thử trong README dùng DB tạm hoặc dữ liệu thiết bị được cấu hình riêng. Chế độ live chỉ đọc webcam/cảm biến của thiết bị; chế độ simulation gắn nhãn và cô lập dữ liệu. Cơ chế email chống trùng theo sự kiện có giới hạn giao nhận SMTP được giải thích trong SOURCE_ANALYSIS.md.
