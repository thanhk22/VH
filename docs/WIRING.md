# Đấu nối một trạm giám sát


| Từ | Đến | Ghi chú |
|---|---|---|
| USB Raspberry Pi | Webcam UVC | Xem chỉ số thiết bị bằng v4l2-ctl |
| Pin 6, GND | GND servo, driver và cực âm nguồn ngoài | Mass chung |
| Pin 12, BCM18 | Signal servo | PWM 50 Hz, xung danh định 1–2 ms |
| Pin 16, BCM23 | IN driver buzzer | Active-high; chọn module có kéo xuống để còi tắt lúc khởi động |
| +5 V nguồn ngoài | V+ servo, cực + buzzer 5 V | Chọn nguồn theo dòng kẹt trục và tải đồng thời |
| Cực − buzzer | OUT− / drain driver | Với buzzer điện từ, dùng driver có diode dập xung hoặc lắp diode song song, cathode về +5 V |
| Nguồn Pi | Cổng nguồn Pi | Giữ đường +5 V ngoài tách khỏi rail +5 V của Pi |

Ngắt nguồn khi đấu dây. Màu dây servo thay đổi theo hãng. Gắn tay đòn ở vị trí giữa và thử góc hẹp trước khi lắp webcam. Giới hạn góc lệnh ban đầu là ±55°, tốc độ tối đa 28°/s. Nếu servo chạy lùi, đổi SERVO_REVERSE=1. GPIO cấu hình theo BCM trong .env; số thứ tự chân vật lý chỉ dùng để lắp dây.

**Kiểm tra trên bàn**. Dừng tiến trình web nếu đang chạy. Kiểm tra nguồn và mức điện áp SDA/SCL khi bus rảnh. Chạy `i2cdetect -y 1` khi bus chỉ có các thiết bị thử đã biết; 0x57 có thể là chip khác cùng họ. Sau đó chạy `python scripts/preflight.py --devices` để đọc part ID 0x11, FIFO và webcam thật. Lệnh mở servo với PWM ban đầu tắt và đặt buzzer về mức tắt. Kiểm tra chuyển động và âm thanh riêng trên thiết bị trước khi vận hành.

Nguồn đối chiếu: [MAX30100, bảng thanh ghi và nguồn](https://www.analog.com/media/en/technical-documentation/data-sheets/MAX30100.pdf) · [Raspberry Pi GPIO](https://www.raspberrypi.com/documentation/computers/raspberry-pi.html#gpio) · [GPIO Zero AngularServo](https://gpiozero.readthedocs.io/en/stable/api_output.html#angularservo).
