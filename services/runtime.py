import base64
import logging
import math
import os
import threading
import time
from collections import deque
from filelock import FileLock
from .alarms import Episode, VitalTrend, alarm_kind
from .emailer import deliver_one
from .email_snapshot import capture_snapshot, enabled as email_image_enabled
from .frame_buffer import FrameBuffer
import uuid

LOG = logging.getLogger(__name__)
PAN_COOLDOWN = 1.0


class PanBusy(RuntimeError):
    pass


def servo_number(name, default, low, high):
    value = float(os.getenv(name, str(default)))
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} phải thuộc [{low}, {high}]")
    return value


def capture_reset_reason(old_epoch, epoch, last_capture, captured, continuity=False):
    if old_epoch != epoch:
        return "camera_epoch"
    gap = captured-last_capture
    if gap <= 0:
        return "nonmonotonic_timestamp"
    if gap > (3.0 if continuity else 2.0):
        return "capture_gap"
    return None


class Runtime:
    def __init__(self, cfg, store):
        self.cfg, self.store = cfg, store
        self.stop = threading.Event()
        self.lock = threading.RLock()
        self.cfg_lock = threading.Lock()
        self.settings = store.settings()
        self.devices = dict.fromkeys(
            ("camera", "ai", "sensor", "servo", "buzzer"), "starting"
        )
        self.live = dict(
            bpm=None, spo2=None, quality="starting", target=None, angle=None, fps=0
        )
        self.readings = deque(maxlen=180)
        self.pipeline = None
        self.raw = self.image = None
        self.frames = FrameBuffer(seconds=3., max_frames=45)
        self.seq = self.image_seq = self.epoch = 0
        self.publisher = None
        self.publisher_seen = 0.0
        self.live["camera_source"] = "pi"
        self.pan_goal = 0.0
        self.pan_ready = False
        self.pan_settled = 0.0
        self.pan_pending = False
        self.pan_side = servo_number("SERVO_SIDE_DEG", 45, 1, 90)
        self.pan_pulse_seconds = servo_number("SERVO_PULSE_SECONDS", 0.1, 0.1, 2.0)
        self.pan_min_us = servo_number("SERVO_MIN_PULSE_US", 1000, 500, 1500)
        self.pan_max_us = servo_number("SERVO_MAX_PULSE_US", 2000, 1500, 2500)
        if self.pan_min_us >= self.pan_max_us:
            raise ValueError("Khoảng xung servo không hợp lệ")
        self.track_session = uuid.uuid4().hex
        self.people = []
        self.image_time = self.sensor_time = 0.0
        self.seen = 0.0
        self.width = cfg.width
        self.threads = []
        self.started = time.monotonic()
        self.guard = FileLock(str(cfg.data / "workers.lock"), thread_local=False)

    def start(self, notify=lambda: None):
        if self.threads:
            return
        self.guard.acquire(timeout=0)
        self.notify = notify
        for fn in (
            self.camera,
            self.inference,
            self.sensor,
            self.servo,
            self.buzzer,
            self.email,
            self.publish,
        ):
            thread = threading.Thread(
                target=self.supervise, args=(fn,), name=fn.__name__, daemon=True
            )
            self.threads.append(thread)
            thread.start()

    def supervise(self, fn):
        while not self.stop.is_set():
            try:
                fn()
            except Exception as exc:
                LOG.exception("Worker %s", fn.__name__)
                key = {"inference": "ai"}.get(fn.__name__, fn.__name__)
                with self.lock:
                    self.devices[key] = "error · " + type(exc).__name__
                    if key == "sensor":
                        self.live.update(bpm=None, spo2=None, quality="error")
                    if key == "camera" and self.publisher:
                        continue
                    if key == "camera":
                        self.raw = self.image = None
                        self.frames.clear()
                        self.epoch += 1
                        self.seen = 0
                    if key in ("camera", "ai"):
                        self.people = []
                        self.live["fps"] = 0
                    if key == "servo":
                        self.live["angle"] = None
                self.stop.wait(3)

    def close(self):
        self.stop.set()
        for t in self.threads:
            t.join(timeout=12)
        if all(not t.is_alive() for t in self.threads):
            self.guard.release()

    def config(self):
        with self.cfg_lock:
            return self.settings.copy()

    def save_config(self, new):
        import json

        with self.cfg_lock:
            with self.store.open() as db:
                db.execute("UPDATE settings SET body=? WHERE id=1", (json.dumps(dict(new, fall_model="fsacnn_t64")),))
            self.settings = new.copy()

    def status(self, key, value):
        with self.lock:
            self.devices[key] = value

    def snapshot(self):
        with self.lock:
            data = dict(
                mode=self.cfg.mode,
                devices=self.devices.copy(),
                **self.live,
                readings=list(self.readings),
                tracks=[
                    {k: v for k, v in p.items() if k != "points"} for p in self.people
                ],
            )
            now = time.monotonic()
            data["capture_fps"] = self.frames.fps(now)
            data.update(pan_goal=self.pan_goal, pan_ready=self.pan_ready,
                        pan_positions=self.pan_positions(),
                        pan_moving=self.pan_pending or now < self.pan_settled)
            if self.raw and now - self.raw[2] > 3:
                data["devices"]["camera"] = "stale"
            if self.seen and now - self.seen > 3:
                data["tracks"] = []
                data["fps"] = 0
                if data["devices"]["ai"] == "ok":
                    data["devices"]["ai"] = "stale"
            if self.sensor_time and now - self.sensor_time > 3:
                data.update(bpm=None, spo2=None, quality="stale")
                data["devices"]["sensor"] = "stale"
        data.update(
            settings=self.config(),
            active=self.store.events(active=True),
            events=self.store.events(),
        )
        return data

    def put_image(self, frame, people, epoch):
        import cv2

        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self.lock:
                if epoch != self.epoch:
                    return
                self.image_seq += 1
                self.image_time = time.monotonic()
                self.image = dict(
                    seq=self.image_seq,
                    width=frame.shape[1],
                    height=frame.shape[0],
                    jpeg=base64.b64encode(jpg).decode("ascii"),
                    tracks=people,
                )

    def switch_camera(self, publisher):
        with self.lock:
            self.publisher = publisher
            self.publisher_seen = time.monotonic()
            self.epoch += 1
            self.raw = self.image = None
            self.frames.clear()
            self.people = []
            self.seen = 0
            self.live.update(camera_source="laptop" if publisher else "pi", fps=0,
                             ai_note="")
            self.devices["camera"] = "starting"

    def camera(self):
        import cv2
        from . import demo

        c = self.cfg
        cam = None
        try:
            while not self.stop.is_set():
                with self.lock:
                    if self.publisher and time.monotonic() - self.publisher_seen > 5:
                        self.switch_camera(None)
                    remote = self.publisher is not None
                    epoch = self.epoch
                if remote:
                    if cam is not None:
                        cam.release()
                        cam = None
                    self.stop.wait(0.1)
                    continue
                if cam is None and not c.sim:
                    cam = cv2.VideoCapture(c.cam)
                    if not cam.isOpened():
                        raise OSError("Webcam chưa sẵn sàng")
                    if os.getenv("VH_CAMERA_MJPG", "0") == "1":
                        accepted = cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                        LOG.info("Camera MJPG requested: %s", accepted)
                    for prop, value in [
                        (cv2.CAP_PROP_FRAME_WIDTH, c.width),
                        (cv2.CAP_PROP_FRAME_HEIGHT, c.height),
                        (cv2.CAP_PROP_FPS, c.fps),
                        (cv2.CAP_PROP_BUFFERSIZE, 1),
                    ]:
                        cam.set(prop, value)
                    if os.getenv("VH_CAMERA_MJPG", "0") == "1":
                        code = int(cam.get(cv2.CAP_PROP_FOURCC))
                        fourcc = "".join(chr((code >> (8*i)) & 255) for i in range(4))
                        print(f"VH_CAMERA format={fourcc!r} reported_fps={cam.get(cv2.CAP_PROP_FPS):.1f} "
                              f"size={cam.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x{cam.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f}", flush=True)
                cycle_start = now = time.monotonic()
                if c.sim:
                    frame = demo.frame_at(now - self.started, c.width, c.height)
                else:
                    ok, frame = cam.read()
                    if not ok:
                        raise OSError("Mất webcam")
                    now = time.monotonic()
                with self.lock:
                    if epoch != self.epoch:
                        continue
                    self.devices["camera"] = "ok"
                    self.seq += 1
                    epoch = self.epoch
                    self.raw = (self.seq, epoch, now, frame)
                    if now > self.pan_settled:
                        self.frames.append(now, frame)
                    raw_preview = self.devices["ai"] != "ok"
                if raw_preview:
                    self.put_image(frame, [], epoch)
                self.stop.wait(max(0.001, 1 / c.fps - (time.monotonic() - cycle_start)))
        finally:
            if cam is not None:
                cam.release()

    def inference(self):
        from . import demo

        if self.cfg.sim:
            pipeline = None
        else:
            from ai.pipeline import Pipeline

            if self.pipeline is None:
                self.pipeline = Pipeline(self.cfg.threads)
            pipeline = self.pipeline
        last_seq, old_epoch, last_capture = -1, -1, 0
        last_output = None
        continuity = os.getenv("VH_TRACK_CONTINUITY", "0") == "1"
        no_fall_alert = os.getenv("VH_DIAG_NO_FALL_ALERT", "0") == "1"
        if no_fall_alert:
            print("VH_DIAG new_red_alerts=disabled (existing red and orange alerts unaffected)", flush=True)
        recovery = {}
        while not self.stop.is_set():
            with self.lock:
                raw = self.raw
                settled = self.pan_settled
                source = self.live["camera_source"]
            if raw is None or raw[0] == last_seq:
                self.stop.wait(0.025)
                continue
            previous_seq = last_seq
            last_seq, epoch, captured, frame = raw
            gap = captured-last_capture if old_epoch == epoch else None
            reason = capture_reset_reason(old_epoch, epoch, last_capture, captured, continuity)
            if pipeline and reason:
                if pipeline.trace:
                    print(f"VH_RESET reason={reason} gap={gap} old_epoch={old_epoch} epoch={epoch}", flush=True)
                pipeline.reset()
            old_epoch, last_capture = epoch, captured
            input_start = time.monotonic()
            if pipeline and pipeline.trace and continuity:
                print(f"VH_INPUT source={source} seq={last_seq} seq_delta={last_seq-previous_seq if previous_seq >= 0 else 0} "
                      f"capture_gap={gap} age_ms={(input_start-captured)*1000:.0f} "
                      f"capture_fps={self.frames.fps(input_start)}", flush=True)
            if captured <= settled:
                if pipeline:
                    if pipeline.trace:
                        print("VH_RESET reason=servo_moving", flush=True)
                    pipeline.reset()
                with self.lock:
                    if epoch != self.epoch:
                        continue
                    self.people = []
                    self.seen = captured
                    self.live["fps"] = 0
                    self.live["ai_note"] = "Đang xoay camera"
                self.put_image(frame, [], epoch)
                continue
            thr = self.config()["threshold"]
            h, w = frame.shape[:2]
            people = (
                demo.people_at(captured - self.started, w, h, thr)
                if self.cfg.sim
                else pipeline.process(frame, thr, captured, history=self.frames.snapshot(start=max(settled, captured-1.5), end=captured))
            )
            with self.lock:
                if epoch != self.epoch:
                    continue
                if captured <= self.pan_settled:
                    if pipeline:
                        pipeline.reset()
                    for person in people:
                        person.update(label="Đang xoay camera", abnormal=None, confidence=None)
                self.people, self.seen, self.width = people, captured, w
                self.devices["ai"] = "ok"
                self.live["ai_note"] = pipeline.state if pipeline else ""
                finished = time.monotonic()
                self.live["fps"] = (
                    round(1 / max(0.001, finished - last_output), 1)
                    if last_output
                    else 0
                )
                last_output = finished
            # Historical replay may confirm a fall just before the detector loses
            # the current box. Persist it separately from display overlays.
            pending = pipeline.pending_falls if pipeline and captured > self.pan_settled else []
            if not no_fall_alert:
                self.update_falls(people, captured, recovery, pending=pending, frame=frame, epoch=epoch)
            if pipeline and pipeline.trace:
                print(f"VH_RATE capture_fps={self.frames.fps(time.monotonic())} ai_fps={self.live['fps']} age_ms={(time.monotonic()-captured)*1000:.0f}", flush=True)
            self.put_image(frame, people, epoch)
            if pipeline and pipeline.trace and continuity:
                print(f"VH_LOOP total_ms={(time.monotonic()-input_start)*1000:.0f} "
                      f"seq={last_seq}", flush=True)

    def email_snapshot(self, kind):
        """Fresh camera context for vital alerts and explicit dashboard tests."""
        if self.cfg.sim or not email_image_enabled(kind) or not self.config().get('recipient', '').strip():
            return None
        with self.lock:
            raw = self.raw
            if (raw is None or raw[1] != self.epoch or raw[2] <= self.pan_settled
                    or time.monotonic() - raw[2] > 3):
                return None
        return capture_snapshot(raw[3], raw[2])

    def update_falls(self, people, captured, recovery, *, pending=(), frame=None, epoch=None):
        labels = {f"red:{self.track_session}:{p['id']}": p["label"] for p in people}
        # Prefer current-frame confirmation. A replay-only event must not be
        # illustrated with a different (possibly already recovered) frame.
        current_ids = {p['id'] for p in people if p['label'] == 'FALL' and not p.get('predicted', False)}
        snapshot = None
        snapshot_attempted = False
        for person in [*people, *pending]:
            key = f"red:{self.track_session}:{person['id']}"
            if person["label"] == "FALL" and not person.get("predicted", False) and key not in recovery:
                score = person.get("abnormal")
                detail = f"ID {person['id']} · P(Fall) {score:.1%}" if score is not None else f"ID {person['id']} · Fall"
                image = None
                if (person['id'] in current_ids and frame is not None and not self.cfg.sim
                        and email_image_enabled('red') and self.config().get('recipient', '').strip()):
                    if not snapshot_attempted:
                        snapshot_attempted = True
                        with self.lock:
                            valid = epoch == self.epoch and captured > self.pan_settled
                        if valid:
                            snapshot = capture_snapshot(frame, captured)
                    image = snapshot
                self.store.start_event(key, detail, self.cfg.sim, snapshot=image)
                recovery[key] = None
        for event in self.store.events(active=True, limit=-1):
            if event["kind"] != "red" or event["is_test"]:
                continue
            key = event["event_key"]
            label = labels.get(key)
            recovered = event["ack"] is not None and (label == "NORMAL" or label is None)
            if not recovered:
                recovery[key] = None
            elif recovery.get(key) is None:
                recovery[key] = captured
            elif captured - recovery[key] >= 3:
                self.store.end_event(key)
                recovery.pop(key, None)

    def sensor(self):
        from hardware.max30100 import MAX30100, PulseWindow
        from . import demo

        c = self.cfg
        dev = None
        trend = VitalTrend()
        orange = Episode(self.store, "orange", c.sim)
        try:
            window = PulseWindow(c.contact, c.intercept, c.slope)
            if not c.sim:
                dev = MAX30100(c.bus)
            last_emit = 0.0
            last_data = time.monotonic()
            while not self.stop.is_set():
                now = time.monotonic()
                if dev:
                    data = dev.samples()
                    if len(data):
                        last_data = now
                        window.add(data)
                    if now - last_data > 1:
                        raise OSError("MAX30100 ngừng trả mẫu")
                if now - last_emit >= 1:
                    last_emit = now
                    quality, bpm, spo2 = (
                        demo.reading_at(now - self.started)
                        if c.sim
                        else window.measure()
                    )
                    cfg = self.config()
                    abnormal, detail = trend.observe(quality, bpm, spo2, now, cfg)
                    orange.update(abnormal, now, cfg["sustain"], detail,
                                  snapshot_factory=lambda: self.email_snapshot("orange"))
                    with self.lock:
                        self.sensor_time = now
                        self.devices["sensor"] = quality
                        self.live.update(bpm=bpm, spo2=spo2, quality=quality)
                        self.readings.append([time.time(), bpm, spo2])
                self.stop.wait(0.05 if c.sim else 0.025)
        finally:
            if dev:
                dev.close()

    def pan_positions(self):
        return [a for a in (-self.pan_side, 0, self.pan_side)
                if self.cfg.servo_min <= a * self.cfg.direction <= self.cfg.servo_max]

    def pan(self, direction):
        with self.lock:
            if self.publisher:
                raise RuntimeError("Servo chỉ điều khiển webcam trên Pi.")
            if not self.pan_ready or self.stop.is_set():
                raise RuntimeError("Servo chưa sẵn sàng.")
            if self.pan_pending or time.monotonic() < self.pan_settled:
                raise PanBusy("Servo đang xoay hoặc chờ ổn định, vui lòng thử lại.")
            allowed = self.pan_positions()
            if direction == "left":
                target = max((a for a in allowed if a < self.pan_goal), default=None)
            elif direction == "right":
                target = min((a for a in allowed if a > self.pan_goal), default=None)
            else:
                raise ValueError("Chỉ nhận hướng trái hoặc phải.")
            if target is None:
                raise ValueError("Đã đến giới hạn camera.")
            self.pan_goal = target
            self.pan_pending = True
            # Freeze inference immediately; only the worker releases this gate.
            self.pan_settled = float("inf")
            self.frames.clear()
            return target

    def servo(self):
        servo = None

        def move(target):
            # No gradual PWM changes: one command, short pulse train, detach.
            if servo is not None:
                try:
                    servo.angle = target * self.cfg.direction
                    self.stop.wait(self.pan_pulse_seconds)
                finally:
                    servo.detach()
            with self.lock:
                self.live["angle"] = target  # commanded, not measured angle
                self.pan_pending = False
                self.pan_settled = time.monotonic() + PAN_COOLDOWN
                self.frames.clear()

        try:
            if not self.cfg.sim:
                from gpiozero import AngularServo
                servo = AngularServo(self.cfg.servo_pin, initial_angle=None,
                                     min_angle=-90, max_angle=90,
                                     min_pulse_width=self.pan_min_us / 1e6,
                                     max_pulse_width=self.pan_max_us / 1e6)
            with self.lock:
                self.pan_ready = False
                self.pan_goal = 0
                self.pan_pending = True
                self.pan_settled = float("inf")
                self.frames.clear()
            move(0)
            with self.lock:
                self.pan_ready = True
                self.devices["servo"] = "Điều khiển tay"
            while not self.stop.wait(0.025):
                with self.lock:
                    if not self.pan_pending:
                        continue
                    target = self.pan_goal
                move(target)
        finally:
            with self.lock:
                self.pan_ready = False
                self.pan_pending = False
                self.pan_settled = time.monotonic() + PAN_COOLDOWN
            if servo is not None:
                servo.close()

    # def buzzer(self):
    #     pin = None
    #     try:
    #         if not self.cfg.sim:
    #             from gpiozero import DigitalOutputDevice

    #             pin = DigitalOutputDevice(self.cfg.buzzer_pin, initial_value=False)
    #         while not self.stop.is_set():
    #             level = alarm_kind(self.store.events(active=True))
    #             on = level == "red" or (
    #                 level == "orange" and time.monotonic() % 1 < 0.35
    #             )
    #             if pin is not None:
    #                 pin.value = bool(on)
    #             self.status("buzzer", level or "idle")
    #             self.stop.wait(0.12)
    #     finally:
    #         if pin is not None:
    #             pin.close()
    # def buzzer(self):
    #     import os
    #     from gpiozero import PWMOutputDevice

    #     # Khởi tạo một lần trong nhánh phần cứng thật
    #     pin = PWMOutputDevice(
    #         self.cfg.buzzer_pin,  # BCM23 = pin vật lý 16
    #         frequency=int(os.getenv("BUZZER_FREQ_HZ", "2800")),
    #         initial_value=0,
    #     )

    #     # Trong vòng lặp, sau khi worker đã tính biến on
    #     pin.value = 0.5 if on else 0
    # def buzzer(self):
    #     import os
    #     import time
    #     from .alarms import alarm_kind

    #     pin = None
    #     try:
    #         if not self.cfg.sim:
    #             from gpiozero import PWMOutputDevice

    #             pin = PWMOutputDevice(
    #                 self.cfg.buzzer_pin,
    #                 frequency=int(os.getenv("BUZZER_FREQ_HZ", "2800")),
    #                 initial_value=0,
    #             )

    #         while not self.stop.is_set():
    #             level = alarm_kind(self.store.events(active=True))

    #             # Đỏ: kêu liên tục. Cam: kêu khoảng 0,35 giây mỗi giây.
    #             on = level == "red" or (
    #                 level == "orange" and time.monotonic() % 1.0 < 0.35
    #             )

    #             if pin is not None:
    #                 pin.value = 0.5 if on else 0.0

    #             self.status("buzzer", level or "idle")
    #             self.stop.wait(0.05)

    #     finally:
    #         if pin is not None:
    #             pin.close()
    def buzzer(self):
        import os
        import time
        from .alarms import alarm_kind

        pin = None
        previous_level = None
        orange_started = 0.0

        try:
            if not self.cfg.sim:
                from gpiozero import PWMOutputDevice

                pin = PWMOutputDevice(
                    self.cfg.buzzer_pin,
                    frequency=int(os.getenv("BUZZER_FREQ_HZ", "2800")),
                    initial_value=0,
                )

            while not self.stop.is_set():
                level = alarm_kind(self.store.events(active=True))
                now = time.monotonic()

                if level == "red":
                    on = True
                elif level == "orange":
                    # Bắt đầu bằng 1 giây kêu, sau đó nghỉ 1 giây.
                    if previous_level != "orange":
                        orange_started = now
                    on = (now - orange_started) % 2.0 < 1.0
                else:
                    on = False

                if pin is not None:
                    pin.value = 0.5 if on else 0.0

                self.status("buzzer", level or "idle")
                previous_level = level
                self.stop.wait(0.1)

        finally:
            if pin is not None:
                pin.close()

    def email(self):
        while not self.stop.is_set():
            if self.cfg.sim or not deliver_one(self.store):
                self.stop.wait(1)

    def publish(self):
        while not self.stop.wait(1):
            self.notify()
