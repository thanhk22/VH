# VITAL HORIZON trên Raspberry Pi · FSACNN T64

Bản này tích hợp pipeline trong Thu_camera_FSACNN_T64_Windows vào dashboard, worker và SQLite của VH-main. Ba file ONNX được sao chép nguyên bản vào `ai/t64/models/`. ByteTrack của VH-main cung cấp ID cho giao diện và servo. Các tệp Stage 1 trong `weights/` là tệp lưu từ dự án trước. Tiến trình live dùng ONNX Runtime CPU.

 > **Fall Recovery V3:** đủ ba trọng số ONNX gốc, kiểm tra SHA-256 khớp. Xem [hướng dẫn triển khai và giới hạn kiểm thử](docs/UPDATE_FALL_V3.md). Không kèm .env, dữ liệu cá nhân, venv Windows/Pi hay các trọng số .pth/.pt legacy không dùng ở chế độ T64.

## Chuyển từ bản đang chạy

Dùng thư mục mới, giữ nguyên môi trường `/home/pi/IoT/VitalHorizon/.venv311`. Làm theo `docs/UPDATE_FALL_V3.md` để sao chép cấu hình riêng và cơ sở dữ liệu nếu cần; kiểm tra model trước khi chạy. Không chạy hai worker cùng sử dụng camera/GPIO.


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

1. YOLOX-Tiny nhận ảnh 416 × 416 và lọc người từ 0,15 để duy trì track, ngưỡng tạo track mới 0,45. RTMPose-T trích 17 khớp COCO cho vùng người trên ảnh gốc.
2. Pipeline giữ tối đa 64 bộ khớp hợp lệ, bắt đầu suy luận từ 5 quan sát như bản Pi cũ. Mỗi bộ cần ít nhất 8 khớp đạt điểm 0,25 và nhìn thấy ít nhất một bên hông. Mã features.py của bản Windows tạo tensor float32 [1, 64, 277] cho fall_best.onnx.
3. Dashboard hiển thị P(Fall). Ngưỡng khởi tạo 0,85 lấy từ best-f1 của bản Windows. Điểm đạt ngưỡng cần kèm diễn biến hạ người nhanh và tư thế nằm để chuyển sang FALL. CHUA XAC NHAN cho biết điểm cao nhưng thiếu bằng chứng chuyển động. Khi đã xác nhận, bộ lọc theo dõi tư thế phục hồi theo thời gian.
4. Sự kiện FALL đi vào luồng cảnh báo đỏ của VH-main, dùng còi, hàng đợi email và lịch sử hiện có. Cảnh báo cam dùng worker MAX30100 riêng.
5. Mỗi Track ID có cửa sổ và bộ lọc chuyển động riêng. Khi chưa đủ 5 mẫu hợp lệ, giao diện hiển thị Đang theo dõi. Khi servo di chuyển, worker bỏ kết quả phân loại và tạo lại lịch sử tư thế để tránh dùng chuyển động camera làm bằng chứng ngã. Mỗi người được xác nhận ngã có một sự kiện riêng. Khoảng cách quan sát thưa cần bằng chứng trung gian; mất dấu ngắn hạn được hỗ trợ bằng replay và ROI detection. Khoảng cách quá 0,8 giây làm mất bằng chứng chuyển động của bộ lọc. Theo dõi FPS suy luận thực tế trên dashboard để đánh giá máy có bắt kịp chuyển động hay không.

## Kiểm thử

~~~bash
python scripts/preflight.py --models
python scripts/preflight.py --image /duong/dan/anh_mot_nguoi.jpg
python -m pip install -r requirements-test.txt
python -m pytest -q
~~~

Bản Windows gốc cung cấp mẫu đối chiếu P(Fall) = 0,644955; V3 xác minh SHA-256, chưa chạy được suy luận ONNX thật trong môi trường đóng gói. Ảnh tĩnh dùng để kiểm tra luồng dữ liệu. Các bài kiểm thử chuyển động dùng chuỗi khớp có kiểm soát. Chưa đo FPS, độ nhạy, báo giả hay độ trễ email trên Raspberry Pi thực tế. Để đánh giá khả năng phát hiện, cần video có diễn biến theo thời gian, gồm cả ngồi xuống, nằm chậm và cảnh nhiều người trong điều kiện camera dự kiến.

Các tệp chính gồm ai/t64/inference.py (YOLOX, RTMPose và phân loại), ai/t64/features.py (277 đặc trưng), ai/t64/motion_filter.py và decision.py (xác nhận), ai/pipeline.py (tích hợp ByteTrack), services/runtime.py (worker, cảnh báo) và database/store.py (ngưỡng lưu trong SQLite).

## V4 — chạy ở FPS thấp

Xem [docs/V4_LOW_FPS.md](docs/V4_LOW_FPS.md) để cài đặt, đo tốc độ và kiểm thử.
