> Tài liệu lưu trữ của VH-main trước khi tích hợp T64. Xem README.md tại thư mục gốc để chạy bản hiện tại.

# VITAL HORIZON · Giám sát sức khỏe trên Raspberry Pi

Ứng dụng Flask cho một Pi và một hộ gia đình. Dashboard hiển thị webcam, từng Track ID, xác suất phân loại, BPM/SpO₂ ước tính, trạng thái thiết bị, lịch sử và xác nhận sự kiện. Mô hình **RTMDet-Nano → ByteTrack → RTMPose-Tiny → FSA-CNN Stage 1** và ba checkpoint lấy từ ZIP gốc. Bộ phân loại trả về Normal/Abnormal. Khi Abnormal đạt ngưỡng, hệ thống phát cảnh báo đỏ **nghi ngờ té ngã**.

- [Phân tích mã nguồn, checkpoint và hợp đồng tensor](docs/SOURCE_ANALYSIS.md)
- [Sơ đồ nối dây và bảng chân GPIO](docs/WIRING.md)
- [Kết quả kiểm thử, phạm vi đã kiểm và nghiệm thu trên Pi](docs/VERIFICATION.md)

## Chạy thử trên máy tính

Dùng Python **3.11**. Lệnh sau chạy từ thư mục chứa README. Bản mô phỏng không yêu cầu webcam, GPIO, PyTorch hoặc tài khoản SMTP.

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/setup_env.py
python app.py
~~~

Trên Windows dùng `py -3.11 -m venv .venv`, sau đó chạy `.venv\Scripts\activate`. Mở **http://127.0.0.1:8000**, chọn đăng ký. Lấy ADMIN_INVITE trong .env để tạo tài khoản quản trị hoặc VIEWER_INVITE để tạo tài khoản chỉ xem. Mật khẩu cá nhân từ 12 ký tự. Script tạo ba khóa độc lập bằng nguồn ngẫu nhiên của hệ điều hành; bảo vệ file .env.

**Thử luồng cảnh báo.** Chế độ simulation có nhãn trên dashboard và ngay trong ảnh. Sau khi khởi động, SpO₂ mô phỏng giảm ở giây 19–40, nhãn Abnormal ở giây 34–42, mất tiếp xúc ở giây 51–57; chu kỳ 65 giây. Với ngưỡng mặc định, có khoảng thời gian chồng cảnh báo để thử ưu tiên đỏ. Nút Khung xương chỉ đổi lớp vẽ trong trình duyệt. Vào Cấu hình cảnh báo, đổi ngưỡng và bấm Lưu và áp dụng. Nút Xác nhận ghi người và thời điểm xử lý. Chọn lại người theo dõi cho phép servo khóa ID đầu tiên ở lần cập nhật tiếp theo. Simulation tách riêng tài khoản, sự kiện và cấu hình với chế độ live.

## Triển khai trên Raspberry Pi

Mục tiêu là **Raspberry Pi OS Bookworm 64-bit, Python 3.11**, Pi 4/5 có đủ RAM để build MMCV. Khuyến nghị thử trên máy 8 GB nếu build trực tiếp. Thời gian build, FPS và giới hạn nhiệt phải đo trên bo thực tế. Kiểm tra với `uname -m` (aarch64), `python3 --version` và `df -h`.

1. Lắp thiết bị theo [sơ đồ](docs/WIRING.md). Bật I²C qua `sudo raspi-config` → Interface Options → I2C. Đăng nhập lại khi thay đổi nhóm thiết bị; kiểm tra tài khoản dịch vụ có quyền video, i2c và gpio.
2. Cài công cụ và tạo môi trường riêng.

~~~bash
sudo apt update
sudo apt install -y python3-venv python3-dev python3-lgpio build-essential cmake ninja-build pkg-config libopenblas-dev libgl1 libglib2.0-0 i2c-tools v4l-utils
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip
bash scripts/install_pi_ai.sh
python scripts/setup_env.py
~~~

Script cài Torch/TorchVision CPU 2.1.0/0.16.0, build MMCV 2.1.0 kèm toán tử CPU với một nhiệm vụ biên dịch, rồi cài MMDetection 3.3.0 và MMPose 1.3.2. `--system-site-packages` cho venv truy cập lgpio của OS. Tên gói lgpio có thể khác trên hệ điều hành khác. Nếu build bị hệ điều hành kết thúc do thiếu RAM, kiểm tra log kernel và build wheel trên một máy ARM64 cùng HĐH/Python/PyTorch. Giữ một bản MMCV duy nhất trong môi trường. MMDetection 3.3.0 ràng buộc MMCV trong khoảng [2.0,2.2). [Bảng tương thích của MMDetection](https://mmdetection.readthedocs.io/en/latest/notes/faq.html).

3. Kiểm file và kiểm thiết bị, khi dịch vụ đang dừng.

~~~bash
v4l2-ctl --list-devices
python scripts/preflight.py --models
python scripts/preflight.py --devices
# Dùng ảnh có người đồng ý tham gia để kiểm cả pose và Stage 1
python scripts/preflight.py --image /duong/dan/anh_kiem_tra.jpg
~~~

4. Trong .env, đặt `MODE=live`, chọn CAMERA_INDEX và kiểm tra các chân BCM. Kiểm tra tín hiệu quang và chiều servo. Đặt SMTP_HOST, SMTP_PORT, SMTP_FROM, SMTP_USER, SMTP_PASSWORD; dùng mật khẩu ứng dụng nếu nhà cung cấp yêu cầu. Dùng `SMTP_TLS=starttls` với port 587, hoặc `implicit` với port 465. Địa chỉ nhận được điền trong dashboard quản trị **ở chế độ live**. Nếu chưa đặt người nhận, sự kiện vẫn được ghi và còi vẫn hoạt động. Muốn mở đầu với các ngưỡng khác, lưu chúng trong dashboard trước khi gắn cảm biến theo dõi.
5. Chạy một process trên Pi.

~~~bash
source .venv/bin/activate
gunicorn --workers 1 --threads 12 --bind 127.0.0.1:8000 wsgi:app
~~~

App giữ camera và model cho toàn bộ client, không chạy Flask reloader hay Gunicorn preload/multiworker. Sau lỗi thiết bị, worker giải phóng và thử mở lại; lỗi camera/sensor/GPIO không tự chuyển sang dữ liệu mô phỏng. Dashboard dùng tài nguyên Bootstrap, Chart.js, Socket.IO được đóng gói, không cần CDN lúc vận hành. Có thể xem từ máy tính qua SSH tunnel:

~~~bash
ssh -L 8000:127.0.0.1:8000 ten_nguoi_dung@dia_chi_pi
~~~

Mở http://127.0.0.1:8000 trên máy tính. Khi triển khai sau reverse proxy HTTPS với tên miền riêng, chuyển tiếp HTTP và WebSocket cùng origin, giữ Host, đặt COOKIE_SECURE=1 và phục vụ đường dẫn gốc /. Khi dùng SSH tunnel với HTTP loopback, giữ COOKIE_SECURE=0. SQLite lưu tại instance/live hoặc instance/simulation; thư mục DATA_DIR trong .env có thể đổi. Mật khẩu sử dụng scrypt. Lịch sử và địa chỉ người thân nằm trong SQLite ở dạng đọc được đối với tài khoản OS có quyền trên thư mục. Đặt quyền sở hữu cho tài khoản chạy ứng dụng; thực hiện sao lưu nhất quán bằng SQLite backup API hoặc khi dịch vụ đã dừng.

## Ngưỡng và cách đọc kết quả

| Tham số | Giá trị ban đầu | Hành vi |
|---|---:|---|
| P(Abnormal) | 0,35 | Cao hơn hoặc bằng ngưỡng → cảnh báo đỏ ngay khi có phân loại |
| BPM thấp / cao | 50 / 110 | Bên ngoài khoảng → theo dõi bất thường |
| SpO₂ thấp | 92% | Thấp hơn ngưỡng → theo dõi bất thường |
| BPM thay đổi so với nền | 25 BPM | So độ lệch tuyệt đối với trung vị các số đo ổn định gần đây |
| SpO₂ giảm so với nền | 4 điểm phần trăm | Phát hiện giảm tương đối so với nền |
| Thời gian xác nhận cam | 10 giây | Yêu cầu bất thường liên tục với dữ liệu đủ chất lượng |
| Trở về bình thường | 3 giây | Đóng đợt cảnh báo, sẵn sàng ghi sự kiện mới |

Đây là giá trị khởi tạo để thử logic. Chọn ngưỡng cho người cụ thể với người có chuyên môn. Nền cần ít nhất 10 số đo hợp lệ, giữ tối đa 30 số đo ổn định, dừng cập nhật trong đợt bất thường và đặt lại khi mất tiếp xúc. Dashboard hiển thị tín hiệu đã lọc khoảng mỗi giây; thời gian khởi tạo cửa sổ quang là 8 giây. Chồng lấp 2 cảnh báo giữ cả hai trong lịch sử. Đỏ cho còi liên tục; khi xác nhận đỏ, còi chuyển sang ngắt quãng nếu cam còn chờ.

**Đo SpO₂.** FIFO MAX30100 trả mẫu IR/đỏ. Code dùng bộ lọc thông dải, bắt đỉnh IR, kiểm hệ số biến thiên khoảng đỉnh, biên độ AC/DC, tương quan IR–đỏ, bão hòa và tiếp xúc. Công thức thử nghiệm là `SpO₂ = intercept − slope × (AC_red/DC_red)/(AC_IR/DC_IR)`. Hai hệ số trong .env phải được đánh giá, hiệu chuẩn theo module và vị trí đo. Chuyển động, tưới máu và các đặc điểm của người dùng đều có thể ảnh hưởng kết quả. Số đo mất/không đủ tin cậy hiện “—”, ngắt đường biểu đồ và đặt lại bộ đếm xác nhận. Hệ thống chưa trải qua thẩm định thiết bị y tế. [Thông tin về giới hạn của phép đo SpO₂, FDA](https://www.fda.gov/medical-devices/products-and-medical-procedures/pulse-oximeters).

## Cấu trúc gói

| Đường dẫn | Nội dung |
|---|---|
| ai/, weights/ | Pipeline CPU, ByteTrack, cấu hình OpenMMLab, kiến trúc và tiền xử lý Stage 1, checkpoint và SHA-256 |
| hardware/ | Driver MAX30100, xử lý tín hiệu và bộ điều khiển góc servo |
| services/ | Worker, chia sẻ trạng thái, xác nhận bất thường, email và mô phỏng |
| database/, routes/ | SQLite, xác thực, cấu hình, camera và API |
| templates/, static/ | Dashboard tiếng Việt và thư viện trình duyệt cục bộ |
| tests/, scripts/, docs/ | Kiểm thử, cài đặt, preflight, sơ đồ và đối chiếu mã gốc |

## Chạy kiểm thử

~~~bash
python -m pip install -r requirements-test.txt
python -m pytest -q
~~~

Các test model thật cần Torch, MMDetection, MMCV có CPU ops và MMPose. Ở môi trường chỉ mô phỏng, pytest đánh dấu bỏ qua test yêu cầu thư viện AI còn thiếu. Kiểm tra tổng số passed/skipped. Bộ test tạo DB tạm và dùng dữ liệu kiểm thử riêng; không gửi email thật hay phát âm thanh.
