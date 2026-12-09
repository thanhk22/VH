# VitalHorizon trên Raspberry Pi 4

## 1. Chuẩn bị Raspberry Pi

Mở terminal trên Pi và kiểm tra:

~~~bash
uname -m
python3.11 --version
~~~

Trình cài của dự án yêu cầu `aarch64` và Python `3.11.x`. Khi đã đúng phiên bản, cắm webcam USB và cài các gói hệ thống:

~~~bash
sudo apt update
sudo apt install -y python3.11-venv python3-lgpio libgl1 libglib2.0-0 v4l-utils
v4l2-ctl --list-devices
~~~

## 2. Cài môi trường Python

**Cài lần đầu trên Pi mới**

~~~bash
python3.11 -m venv --system-site-packages .venv311
source .venv311/bin/activate
bash scripts/install_pi_ai.sh
~~~

Trình cài kiểm tra môi trường, cài thư viện và tự chạy thử ba model ONNX. Tùy chọn `--system-site-packages` giúp Python trong venv dùng được `lgpio` của Pi OS.

## 3. Tạo cấu hình và chọn webcam

Trong thư mục chứa `app.py`, tạo cấu hình lần đầu:

~~~bash
python scripts/setup_env.py
nano .env
~~~

Nếu đã có `.env`, mở trực tiếp bằng `nano .env`. Chỉnh các dòng có sẵn như sau, giữ các khóa do script đã tạo:

~~~dotenv
MODE=live
PORT=8000
CAMERA_INDEX=0
CAMERA_WIDTH=640
CAMERA_HEIGHT=480
SERVO_GPIO=18
BUZZER_GPIO=23
GPIOZERO_PIN_FACTORY=lgpio
VH_LOW_FPS=1
~~~

`CAMERA_INDEX=0` ứng với `/dev/video0`. Nếu webcam có nhiều nút video, chọn nút trả về định dạng hình ảnh khi chạy `v4l2-ctl -d /dev/video0 --list-formats-ext`. Chân tín hiệu servo mặc định là **BCM18 (chân vật lý 12)**, còi là **BCM23 (chân vật lý 16)**.

Nếu cần gửi email, điền `SMTP_HOST`, `SMTP_FROM`, `SMTP_USER` và `SMTP_PASSWORD` theo tài khoản gửi. Dùng `SMTP_PORT=587` với `SMTP_TLS=starttls`, hoặc `SMTP_PORT=465` với `SMTP_TLS=implicit` theo nhà cung cấp. Giữ riêng file `.env` vì chứa thông tin đăng nhập và mã đăng ký quản trị.

Trong nano, nhấn **Ctrl+O**, **Enter**, rồi **Ctrl+X** để lưu và thoát.

## 4. Kiểm tra phần cứng và chạy web

Dừng phiên VH-T64 cũ bằng **Ctrl+C** ở terminal đang chạy ứng dụng để giải phóng webcam và GPIO. Tại thư mục bản Fall Only, trong venv:

~~~bash
python scripts/preflight.py --devices
~~~

Tìm ba dòng `[OK]` cho webcam, còi PWM và servo. Kiểm tra này đọc ảnh thật từ webcam và thử cấp phát GPIO. Còi có thể im và servo đứng yên trong bước này.

~~~bash
hostname -I
python app.py
~~~

Giữ terminal mở. Trên Pi, vào **http://127.0.0.1:8000**. Trên máy tính hoặc điện thoại cùng mạng, mở **http://IP_CUA_PI:8000**, thay tên mẫu bằng địa chỉ mạng của Pi.

Chọn **Đăng ký**. Để tạo tài khoản quản trị, nhập giá trị `ADMIN_INVITE` trong `.env` vào ô mã mời. Để tạo tài khoản người dùng thường, để trống ô này. Đăng nhập và kiểm tra hình camera trên dashboard. Khi dùng chức năng thử cảnh báo ngã của quản trị viên, hệ thống có thể kích hoạt còi và gửi email thật nếu đã cấu hình.

## 5. Chạy lại sau khi khởi động Pi

Nếu tạo venv mới ở bước 3, dùng:

~~~bash
cd ~/IoT/VH-T64
source .venv311/bin/activate
python app.py
~~~

Dừng ứng dụng bằng **Ctrl+C**.

## Khi gặp lỗi

| Hiện tượng | Cách kiểm tra |
|---|---|
| Trình cài yêu cầu Bookworm 64-bit và venv Python 3.11 | Kiểm tra lại `uname -m`, `python --version`, `which python` sau khi kích hoạt venv. Đường dẫn Python phải thuộc venv đã chọn. |
| Webcam lỗi hoặc màn hình đen | Dừng web, kiểm tra lại `v4l2-ctl --list-devices`, sửa `CAMERA_INDEX` rồi chạy lại `python scripts/preflight.py --devices`. |
| Muốn thử giao diện khi chưa nối thiết bị | Trong venv chạy `MODE=simulation python app.py`. Dừng bằng Ctrl+C trước khi chạy live. |
| Pi mở được web nhưng Windows không mở được | Dùng địa chỉ IP của Pi trên cùng mạng và đúng cổng trong `.env`. Trên Windows, `127.0.0.1` trỏ về chính máy Windows. |
| Cần kiểm tra lại AI sau khi đổi môi trường | Từ thư mục dự án chạy `python scripts/preflight.py --models`. Phép thử này xác minh model và chạy suy luận mẫu. Việc đánh giá khả năng bắt ngã nhanh cần video có chuyển động thực tế. |
