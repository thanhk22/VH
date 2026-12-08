"""Run from the unpacked source. Stop the service before a device check."""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from ai.actions import verify_weights
from config import Settings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", action="store_true")
    parser.add_argument("--devices", action="store_true")
    parser.add_argument(
        "--image",
        type=Path,
        help="Photo containing a consenting subject for a pipeline check",
    )
    parser.add_argument("--skip-sensor", action="store_true", help="Bỏ qua MAX30100 khi kiểm thiết bị")
    parser.add_argument(
        "--test-motion",
        action="store_true",
        help="Cho còi kêu liên tục và servo quét qua lại 90° đến khi nhấn Ctrl+C",
    )
    args = parser.parse_args()
    if args.test_motion:
        test_buzzer_servo(Settings())
        return
    if args.skip_sensor and not args.devices:
        parser.error("--skip-sensor cần đi kèm --devices")
    verify_weights()
    print("SHA-256: OK (3 checkpoint)")
    if args.models or args.image:
        from ai.pipeline import Pipeline
        import cv2

        pipeline = Pipeline()
        if args.image:
            frame = cv2.imread(str(args.image))
            if frame is None:
                raise ValueError("Không đọc được ảnh")
            start = time.perf_counter()
            for i in range(17):
                people = pipeline.process(frame, 0.35, timestamp=i / 10)
            if not any(p["confidence"] is not None for p in people):
                raise RuntimeError(
                    "Không đủ khớp tin cậy để thử toàn pipeline trên ảnh này"
                )
            print([(p["id"], p["label"], p["confidence"]) for p in people])
            print(f"17 khung lặp trên CPU này: {time.perf_counter() - start:.2f} giây")
        else:
            pipeline.process(np.zeros((480, 640, 3), np.uint8), 0.35)
            print(
                "Detector + ByteTrack chạy, cấu hình pose/Stage 1 load thành công. Dùng --image để thử đủ 4 bước."
            )
    if args.devices:
        c = Settings()
        checks = [("Webcam", check_camera), ("Còi PWM", check_buzzer), ("Servo", check_servo)]
        if not args.skip_sensor:
            checks.append(("MAX30100", check_sensor))
        failed = False
        for name, check in checks:
            try:
                print(f"[OK] {name}: {check(c)}")
            except Exception as exc:
                failed = True
                print(f"[LỖI] {name}: {type(exc).__name__}: {exc}")
        if args.skip_sensor:
            print("[BỎ QUA] MAX30100")
        if failed:
            raise SystemExit(1)


def check_camera(c):
    import cv2
    cam = cv2.VideoCapture(c.cam)
    try:
        ok, frame = cam.read()
        if not ok or frame is None:
            raise OSError("Webcam không trả frame")
        return f"Webcam BGR {frame.shape}"
    finally:
        cam.release()


def check_buzzer(c):
    import os
    from gpiozero import PWMOutputDevice
    hz = int(os.getenv("BUZZER_FREQ_HZ", "2000"))
    with PWMOutputDevice(c.buzzer_pin, frequency=hz, initial_value=0):
        return f"BCM{c.buzzer_pin}, PWM {hz} Hz, duty 0%; chưa thử âm thanh"


def check_servo(c):
    from gpiozero import AngularServo
    with AngularServo(c.servo_pin, initial_angle=None):
        return f"BCM{c.servo_pin}, đã cấp phát PWM; chưa thử chuyển động"


def check_sensor(c):
    from hardware.max30100 import MAX30100
    sensor = MAX30100(c.bus)
    try:
        count = 0
        for _ in range(40):
            time.sleep(0.025)
            count += len(sensor.samples())
        if count < 50:
            raise OSError(f"Không đủ dữ liệu FIFO ({count} mẫu)")
        return f"đúng part ID; {count} mẫu trong khoảng 1 giây"
    finally:
        sensor.close()

def test_buzzer_servo(c):
    import os
    from gpiozero import AngularServo, PWMOutputDevice

    frequency = int(os.getenv("BUZZER_FREQ_HZ", "2800"))
    left, right = -90, 90

    if frequency <= 0:
        raise ValueError("BUZZER_FREQ_HZ phải lớn hơn 0")
    if left < c.servo_min or right > c.servo_max:
        raise ValueError(
            f"Cung thử {left}° đến {right}° vượt giới hạn đã cấu hình "
            f"({c.servo_min}° đến {c.servo_max}°)."
        )

    with (
        PWMOutputDevice(
            c.buzzer_pin,
            frequency=frequency,
            initial_value=0,
        ) as buzzer,
        AngularServo(
            c.servo_pin,
            min_angle=-90,
            max_angle=90,
            min_pulse_width=0.001,
            max_pulse_width=0.002,
            initial_angle=None,
        ) as servo,
    ):
        print(f"Còi BCM{c.buzzer_pin}: {frequency} Hz, kêu liên tục.")
        print(f"Servo BCM{c.servo_pin}: quét {left}° đến {right}°. Ctrl+C để dừng.")

        positions = (0, 90, 180, 0)
        hold_seconds = 1.0  # Thời gian chờ ở mỗi vị trí

        try:
            buzzer.value = 0.5  # Còi thụ động kêu liên tục

            while True:
                for position in positions:
                    servo.angle = position - 90
                    print(f"Đặt góc servo: {position}°", flush=True)
                    time.sleep(hold_seconds)

        except KeyboardInterrupt:
            print("\nĐã dừng phép thử.")
        finally:
            buzzer.off()
            servo.detach()
        # angle = 0
        # direction = 1
        # try:
        #     servo.angle = angle
        #     buzzer.value = 0.5  # Xung vuông 50%, duy trì suốt phép thử
        #     time.sleep(0.5)

        #     while True:
        #         angle += direction
        #         servo.angle = angle

        #         if angle >= right:
        #             direction = -1
        #         elif angle <= left:
        #             direction = 1

        #         time.sleep(1.0 / c.speed)  # Mỗi bước 1°, tốc độ lấy từ .env

        # except KeyboardInterrupt:
        #     print("\nĐã dừng phép thử.")
        # finally:
        #     buzzer.off()
        #     servo.detach()

if __name__ == "__main__":
    main()
