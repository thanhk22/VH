# VITAL HORIZON trên Raspberry Pi · FSACNN T64

Bản này tích hợp pipeline trong Thu_camera_FSACNN_T64_Windows vào dashboard, worker và SQLite của VH-main. Ba file ONNX được sao chép nguyên bản vào `ai/t64/models/`. ByteTrack của VH-main cung cấp ID cho giao diện và servo. Các tệp Stage 1 trong `weights/` là tệp lưu từ dự án trước. Tiến trình live dùng ONNX Runtime CPU.

## Chuyển từ bản đang chạy

Dừng tiến trình web cũ bằng Ctrl+C hoặc dừng dịch vụ đang chạy nó. Chép ZIP vào ~/IoT trên Pi. Các lệnh dưới đây dùng thư mục đích mới và venv Python 3.11 hiện có. Nếu đã có thư mục VH-T64 từ lần thử trước, chọn một thư mục giải nén mới để tránh ghi đè dữ liệu.

~~~bash
cd ~/IoT
unzip VH_T64_Raspberry_Pi.zip
cd VH-T64
cp ../VitalHorizon/.env .env
if [ -d ../VitalHorizon/instance ]; then cp -a ../VitalHorizon/instance .; fi
source ../VitalHorizon/.venv311/bin/activate
python -m pip install --only-binary=onnxruntime 'onnxruntime==1.20.1'
python scripts/preflight.py --models
~~~

Nếu .env có DATA_DIR riêng, sao chép thư mục dữ liệu đó trong lúc dịch vụ đã dừng và đặt DATA_DIR trong .env mới trỏ tới bản sao. Tài khoản, email người nhận và lịch sử nằm trong SQLite theo chế độ live/simulation. Khi mở cơ sở dữ liệu cũ lần đầu, ứng dụng đổi ngưỡng AI sang 0,85 một lần. Có thể lưu ngưỡng mới qua dashboard.

Để chạy với camera thật:

~~~bash
MODE=live python app.py
~~~

Mở http://127.0.0.1:8000 trên Pi. Nếu truy cập từ máy tính, mở tunnel bằng `ssh -L 8000:127.0.0.1:8000 pi@DIA_CHI_PI` rồi mở cùng địa chỉ trên trình duyệt. Người dùng đăng nhập có thể bấm hai nút trên camera để quay trái/phải 5° mỗi lần. Servo chỉ phát lệnh góc sau khi người dùng bấm. Lần đầu giả định mốc giữa là 0° vì servo không có phản hồi vị trí. Chỉnh SERVO_REVERSE=1 nếu chiều quay bị ngược. Các giới hạn góc và tốc độ trong .env vẫn áp dụng. SERVO_TRACKING cũ không còn dùng. Với systemd, trỏ WorkingDirectory tới thư mục mới và ExecStart tới app mới với đường dẫn Python của venv. Chỉ chạy một tiến trình sở hữu camera/GPIO.

## Cài mới trên Pi OS 64-bit với Python 3.11

~~~bash
sudo apt update
sudo apt install -y python3-venv python3-lgpio libgl1 libglib2.0-0 i2c-tools v4l-utils
python3.11 -m venv --system-site-packages .venv311
source .venv311/bin/activate
bash scripts/install_pi_ai.sh
python scripts/setup_env.py
~~~

Các lệnh giả định python3.11 có sẵn và lgpio của HĐH tương thích với trình thông dịch đó. Cấu hình MODE, CAMERA_INDEX, GPIO và SMTP trong .env. Tham khảo [sơ đồ nối dây](docs/WIRING.md). Dùng `python scripts/preflight.py --devices --skip-sensor` khi chưa lắp MAX30100. Dừng web trước khi kiểm thiết bị. Để thử riêng giao diện, chạy `MODE=simulation python app.py`.

## Cách hệ thống xác nhận ngã

1. YOLOX-Tiny nhận ảnh 416 × 416 và lọc người ở ngưỡng 0,45. RTMPose-T trích 17 khớp COCO cho vùng người trên ảnh gốc.
2. Pipeline thu 64 bộ khớp hợp lệ. Mỗi bộ cần ít nhất 8 khớp đạt điểm 0,25 và nhìn thấy ít nhất một bên hông. Mã features.py của bản Windows tạo tensor float32 [1, 64, 277] cho fall_best.onnx.
3. Dashboard hiển thị P(Fall). Ngưỡng khởi tạo 0,85 lấy từ best-f1 của bản Windows. Điểm đạt ngưỡng cần kèm diễn biến hạ người nhanh và tư thế nằm để chuyển sang FALL. CHUA XAC NHAN cho biết điểm cao nhưng thiếu bằng chứng chuyển động. Khi đã xác nhận, bộ lọc theo dõi tư thế phục hồi theo thời gian.
4. Sự kiện FALL đi vào luồng cảnh báo đỏ của VH-main, dùng còi, hàng đợi email và lịch sử hiện có. Cảnh báo cam dùng worker MAX30100 riêng.
5. Mỗi Track ID có cửa sổ và bộ lọc chuyển động riêng. Khi chưa đủ 64 mẫu hợp lệ, giao diện hiển thị Đang theo dõi. Khi servo di chuyển, worker bỏ kết quả phân loại và tạo lại lịch sử tư thế để tránh dùng chuyển động camera làm bằng chứng ngã. Mỗi người được xác nhận ngã có một sự kiện riêng. Khoảng cách giữa hai quan sát vượt 0,35 giây làm mất lịch sử chuyển động ngắn hạn. Theo dõi FPS suy luận thực tế trên dashboard để đánh giá máy có bắt kịp chuyển động hay không.

## Kiểm thử

~~~bash
python scripts/preflight.py --models
python scripts/preflight.py --image /duong/dan/anh_mot_nguoi.jpg
python -m pip install -r requirements-test.txt
python -m pytest -q
~~~

Trên CPU x86-64, đã chạy ba mô hình thật, đối chiếu P(Fall) của mẫu gốc bằng 0,644955 và chạy pipeline với 64 lần lặp ảnh một người. Ảnh tĩnh dùng để kiểm tra luồng dữ liệu. Các bài kiểm thử chuyển động dùng chuỗi khớp có kiểm soát. Chưa đo FPS, độ nhạy, báo giả hay độ trễ email trên Raspberry Pi thực tế. Để đánh giá khả năng phát hiện, cần video có diễn biến theo thời gian, gồm cả ngồi xuống, nằm chậm và cảnh nhiều người trong điều kiện camera dự kiến.

Các tệp chính gồm ai/t64/inference.py (YOLOX, RTMPose và phân loại), ai/t64/features.py (277 đặc trưng), ai/t64/motion_filter.py và decision.py (xác nhận), ai/pipeline.py (tích hợp ByteTrack), services/runtime.py (worker, cảnh báo) và database/store.py (ngưỡng lưu trong SQLite).
