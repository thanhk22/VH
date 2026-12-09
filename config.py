import math
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")


def number(name, default, lo, hi, cast=float):
    value = cast(os.getenv(name, str(default)))
    if not math.isfinite(value) or not lo <= value <= hi:
        raise ValueError(f"{name} phải thuộc [{lo}, {hi}]")
    return value


class Settings:
    def __init__(self):
        self.mode = os.getenv("MODE", "live")
        if self.mode not in ("live", "simulation"):
            raise ValueError("MODE phải là live hoặc simulation")
        self.sim = self.mode == "simulation"
        self.data = Path(os.getenv("DATA_DIR", ROOT / "instance")) / self.mode
        self.data.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.key = os.getenv("SECRET_KEY", "")
        self.admin_code = os.getenv("ADMIN_INVITE", "")
        self.viewer_code = os.getenv("VIEWER_INVITE", "")
        if (
            min(map(len, (self.key, self.admin_code, self.viewer_code))) < 24
            or len({self.key, self.admin_code, self.viewer_code}) != 3
        ):
            raise ValueError("Tạo ba khóa độc lập bằng python scripts/setup_env.py")
        self.cam = number("CAMERA_INDEX", 0, 0, 99, int)
        self.fps = number("CAMERA_FPS", 12, 1, 30, int)
        self.width = number("CAMERA_WIDTH", 640, 160, 1920, int)
        self.height = number("CAMERA_HEIGHT", 480, 120, 1080, int)
        self.threads = number("AI_THREADS", 2, 1, 8, int)
        self.servo_pin = number("SERVO_GPIO", 18, 0, 27, int)
        self.buzzer_pin = number("BUZZER_GPIO", 23, 0, 27, int)
        if len({self.servo_pin, self.buzzer_pin, 2, 3}) != 4:
            raise ValueError("GPIO trùng với nhau hoặc với bus I2C mặc định")
        self.bus = number("I2C_BUS", 1, 0, 255, int)
        self.servo_min = number("SERVO_MIN_DEG", -55, -90, 0)
        self.servo_max = number("SERVO_MAX_DEG", 55, 0, 90)
        self.speed = number("SERVO_SPEED_DPS", 28, 1, 90)
        self.dead = number("SERVO_DEAD_ZONE", 0.12, 0, 0.8)
        self.direction = -1 if os.getenv("SERVO_REVERSE", "0") == "1" else 1
        self.contact = number("IR_CONTACT_MIN", 4500, 1, 65534)
        self.intercept = number("SPO2_INTERCEPT", 110, 50, 150)
        self.slope = number("SPO2_SLOPE", 25, 1, 80)
