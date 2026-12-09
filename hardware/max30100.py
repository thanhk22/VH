"""MAX30100 (part ID 0x11). 100 Hz, 16-bit, 4 bytes/sample, IR before red."""

import time
from collections import deque
import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks

RATE = 100
ADDR = 0x57


class MAX30100:
    def __init__(self, bus):
        from smbus2 import SMBus

        self.bus = SMBus(bus)
        try:
            if self.read(0xFF) != 0x11:
                raise OSError("Sai part ID MAX30100")
            self.write(0x06, 0x40)
            for _ in range(50):
                time.sleep(0.01)
                if not self.read(0x06) & 0x40:
                    break
            else:
                raise OSError("Reset MAX30100 timeout")
            for reg in (2, 3, 4):
                self.write(reg, 0)
            self.write(0x07, 0x47)  # high resolution, 100 Hz, 1600 us
            self.write(0x09, 0x44)  # 14.2 mA each
            self.write(0x06, 0x03)
        except BaseException:
            self.bus.close()
            raise

    def write(self, reg, value):
        self.bus.write_byte_data(ADDR, reg, value)

    def read(self, reg):
        return self.bus.read_byte_data(ADDR, reg)

    def samples(self):
        from smbus2 import i2c_msg

        w, overflow, r = self.bus.read_i2c_block_data(ADDR, 2, 3)
        if overflow:
            raise OSError("FIFO quá tải")
        count = (w - r) & 15
        if not count:
            return []
        data = i2c_msg.read(ADDR, 4 * count)
        self.bus.i2c_rdwr(i2c_msg.write(ADDR, [5]), data)
        return np.frombuffer(bytes(data), dtype=">u2").reshape(-1, 2)

    def close(self):
        try:
            self.write(6, 0x80)
        finally:
            self.bus.close()


class PulseWindow:
    def __init__(self, contact, intercept, slope):
        self.buf = deque(maxlen=RATE * 8)
        self.contact = contact
        self.intercept, self.slope = intercept, slope
        self.filter = butter(3, [0.5, 4.0], btype="bandpass", fs=RATE, output="sos")
        self.status = "warmup"

    def add(self, samples):
        for ir, red in samples:
            if min(ir, red) <= 0 or ir < self.contact or max(ir, red) >= 65000:
                self.buf.clear()
                self.status = "no_contact" if ir < self.contact else "poor_signal"
            else:
                self.buf.append((ir, red))
                self.status = "warmup"

    def measure(self):
        if len(self.buf) < self.buf.maxlen:
            return self.status, None, None
        data = np.array(self.buf, dtype=float)
        dc = np.median(data, axis=0)
        filtered = sosfiltfilt(self.filter, data, axis=0)[50:-50]
        acdc = np.std(filtered, axis=0) / dc
        if (
            np.min(acdc) < 0.0008
            or np.max(acdc) > 0.15
            or np.corrcoef(filtered.T)[0, 1] < 0.75
        ):
            return "poor_signal", None, None
        ir = filtered[:, 0]
        peaks, _ = find_peaks(
            ir, distance=int(0.29 * RATE), prominence=0.7 * np.std(ir)
        )
        gaps = np.diff(peaks) / RATE
        if len(gaps) < 3 or np.std(gaps) / np.mean(gaps) > 0.18:
            return "poor_signal", None, None
        bpm = 60 / np.median(gaps)
        spo2 = self.intercept - self.slope * acdc[1] / acdc[0]
        if not 30 <= bpm <= 200 or not 50 <= spo2 <= 103:
            return "poor_signal", None, None
        return "ok", round(float(bpm), 1), round(min(100.0, float(spo2)), 1)
