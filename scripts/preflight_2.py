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
    args = parser.parse_args()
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
        from hardware.max30100 import MAX30100
        from gpiozero import AngularServo, DigitalOutputDevice
        import cv2

        c = Settings()
        cam = cv2.VideoCapture(c.cam)
        try:
            ok, f = cam.read()
            if not ok:
                raise OSError("Webcam không trả frame")
            print("Webcam BGR:", f.shape)
        finally:
            cam.release()
        sensor = MAX30100(c.bus)
        try:
            count = 0
            for _ in range(40):
                time.sleep(0.025)
                count += len(sensor.samples())
            if count < 50:
                raise OSError("Không đủ dữ liệu FIFO")
            print("MAX30100 đúng part ID; mẫu / khoảng 1 giây:", count)
        finally:
            sensor.close()
        with (
            DigitalOutputDevice(c.buzzer_pin, initial_value=False),
            AngularServo(c.servo_pin, initial_angle=None),
        ):
            print(
                "GPIO/PWM cấp phát được; chưa thử âm thanh, hướng và giới hạn cơ khí."
            )


if __name__ == "__main__":
    main()
