# Đấu nối một trạm giám sát

![Sơ đồ nối dây](wiring.png)

Sơ đồ giả định bo Raspberry Pi đầu cắm 40 chân, breakout MAX30100 có ổn áp và hỗ trợ cả VIN 3,3 V lẫn I²C mức 3,3 V, servo vị trí chấp nhận PWM 3,3 V, buzzer **chủ động** 5 V và module MOSFET low-side nhận logic 3,3 V. Kiểm tra ký hiệu, sơ đồ breakout và datasheet linh kiện đang có trước khi cấp nguồn. Chip MAX30100 rời cần nguồn lõi 1,8 V và nguồn LED riêng. Nếu breakout kéo SDA/SCL lên 1,8 V hoặc 5 V, cần chuyển mức I²C hai chiều phù hợp và kiểm tra điện áp phía Pi.

| Từ | Đến | Ghi chú |
|---|---|---|
| USB Raspberry Pi | Webcam UVC | Xem chỉ số thiết bị bằng v4l2-ctl |
| Pin 1, 3V3 | VIN breakout tương thích | Nguồn logic cảm biến theo đúng bo |
| Pin 3, BCM2 / SDA1 | SDA | I²C bus 1, địa chỉ 7-bit 0x57 |
| Pin 5, BCM3 / SCL1 | SCL | Dùng bus phần cứng khai báo trong hệ điều hành |
| Pin 6, GND | GND cảm biến, servo, driver và cực âm nguồn ngoài | Mass chung |
| Pin 12, BCM18 | Signal servo | PWM 50 Hz, xung danh định 1–2 ms |
| Pin 16, BCM23 | IN driver buzzer | Active-high; chọn module có kéo xuống để còi tắt lúc khởi động |
| +5 V nguồn ngoài | V+ servo, cực + buzzer 5 V | Chọn nguồn theo dòng kẹt trục và tải đồng thời |
| Cực − buzzer | OUT− / drain driver | Với buzzer điện từ, dùng driver có diode dập xung hoặc lắp diode song song, cathode về +5 V |
| Nguồn Pi | Cổng nguồn Pi | Giữ đường +5 V ngoài tách khỏi rail +5 V của Pi |

Ngắt nguồn khi đấu dây. Màu dây servo thay đổi theo hãng. Gắn tay đòn ở vị trí giữa và thử góc hẹp trước khi lắp webcam. Giới hạn góc lệnh ban đầu là ±55°, tốc độ tối đa 28°/s. Nếu servo chạy lùi, đổi SERVO_REVERSE=1. GPIO cấu hình theo BCM trong .env; số thứ tự chân vật lý chỉ dùng để lắp dây. Chân SDA/SCL của bus 1 do hệ điều hành định tuyến. Khi chọn bus khác, kiểm tra chân theo device tree và tránh xung đột với servo/buzzer.

**Kiểm tra trên bàn**. Dừng tiến trình web nếu đang chạy. Kiểm tra nguồn và mức điện áp SDA/SCL khi bus rảnh. Chạy `i2cdetect -y 1` khi bus chỉ có các thiết bị thử đã biết; 0x57 có thể là chip khác cùng họ. Sau đó chạy `python scripts/preflight.py --devices` để đọc part ID 0x11, FIFO và webcam thật. Lệnh mở servo với PWM ban đầu tắt và đặt buzzer về mức tắt. Kiểm tra chuyển động và âm thanh riêng trên thiết bị trước khi vận hành.

Nguồn đối chiếu: [MAX30100, bảng thanh ghi và nguồn](https://www.analog.com/media/en/technical-documentation/data-sheets/MAX30100.pdf) · [Raspberry Pi GPIO](https://www.raspberrypi.com/documentation/computers/raspberry-pi.html#gpio) · [GPIO Zero AngularServo](https://gpiozero.readthedocs.io/en/stable/api_output.html#angularservo).
