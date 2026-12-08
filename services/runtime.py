import base64
import logging
import threading
import time
from collections import deque
from filelock import FileLock
from .alarms import Episode, VitalTrend, alarm_kind
from .emailer import deliver_one
from hardware.servo import ServoControl

LOG = logging.getLogger(__name__)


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
        self.seq = self.image_seq = self.epoch = 0
        self.target_id = None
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
                    if key == "camera":
                        self.raw = self.image = None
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
                db.execute("UPDATE settings SET body=? WHERE id=1", (json.dumps(new),))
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

    def camera(self):
        import cv2
        from . import demo

        c = self.cfg
        cam = None
        try:
            if not c.sim:
                cam = cv2.VideoCapture(c.cam)
                if not cam.isOpened():
                    raise OSError("Webcam chưa sẵn sàng")
                for prop, value in [
                    (cv2.CAP_PROP_FRAME_WIDTH, c.width),
                    (cv2.CAP_PROP_FRAME_HEIGHT, c.height),
                    (cv2.CAP_PROP_FPS, c.fps),
                    (cv2.CAP_PROP_BUFFERSIZE, 1),
                ]:
                    cam.set(prop, value)
            while not self.stop.is_set():
                now = time.monotonic()
                if c.sim:
                    frame = demo.frame_at(now - self.started, c.width, c.height)
                else:
                    ok, frame = cam.read()
                    if not ok:
                        raise OSError("Mất webcam")
                with self.lock:
                    self.devices["camera"] = "ok"
                    self.seq += 1
                    epoch = self.epoch
                    self.raw = (self.seq, epoch, now, frame)
                    raw_preview = self.devices["ai"] != "ok"
                if raw_preview:
                    self.put_image(frame, [], epoch)
                self.stop.wait(max(0.001, 1 / c.fps - (time.monotonic() - now)))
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
        red = Episode(self.store, "red", self.cfg.sim)
        last_seq, old_epoch, last_capture = -1, -1, 0
        last_output = None
        # Recovery must be observed for people involved, even if a bystander is normal.
        incident_ids = set()
        if red.active:
            import re

            for event in self.store.events(active=True):
                if event["kind"] == "red":
                    incident_ids.update(
                        map(int, re.findall(r"ID (\d+)", event["detail"]))
                    )
        while not self.stop.is_set():
            with self.lock:
                raw = self.raw
            if raw is None or raw[0] == last_seq:
                self.stop.wait(0.025)
                continue
            last_seq, epoch, captured, frame = raw
            if pipeline and (old_epoch != epoch or captured - last_capture > 2):
                pipeline.reset()
            old_epoch, last_capture = epoch, captured
            thr = self.config()["threshold"]
            h, w = frame.shape[:2]
            people = (
                demo.people_at(captured - self.started, w, h, thr)
                if self.cfg.sim
                else pipeline.process(frame, thr, captured)
            )
            falls = [p for p in people if p["label"] == "Abnormal"]
            normals = {p["id"] for p in people if p["label"] == "Normal"}
            if falls:
                incident_ids.update(p["id"] for p in falls)
                evidence = True
            elif normals and incident_ids.issubset(normals):
                evidence = False
            else:
                evidence = None
            # Once acknowledged, disappearance can close an episode after a quiet period.
            if (
                evidence is None
                and red.active
                and any(
                    e["kind"] == "red" and e["ack"] is not None
                    for e in self.store.events(active=True)
                )
            ):
                evidence = False
            with self.lock:
                if epoch != self.epoch:
                    continue
                if self.target_id is None and people:
                    self.target_id = people[0]["id"]
                self.people, self.seen, self.width = people, captured, w
                self.devices["ai"] = "ok"
                finished = time.monotonic()
                self.live["fps"] = (
                    round(1 / max(0.001, finished - last_output), 1)
                    if last_output
                    else 0
                )
                last_output = finished
            detail = ", ".join(
                f"ID {p['id']} · P(Abnormal) {p['abnormal']:.1%}" for p in falls
            )
            red.update(evidence, captured, 0, detail)
            if not red.active:
                incident_ids.clear()
            self.put_image(frame, people, epoch)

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
                    orange.update(abnormal, now, cfg["sustain"], detail)
                    with self.lock:
                        self.sensor_time = now
                        self.devices["sensor"] = quality
                        self.live.update(bpm=bpm, spo2=spo2, quality=quality)
                        self.readings.append([time.time(), bpm, spo2])
                self.stop.wait(0.05 if c.sim else 0.025)
        finally:
            if dev:
                dev.close()

    def servo(self):
        ctl = getattr(self, "controller", None) or ServoControl(self.cfg)
        self.controller = ctl
        prev = time.monotonic()
        servo = None
        try:
            if not self.cfg.sim:
                from gpiozero import AngularServo

                servo = AngularServo(
                    self.cfg.servo_pin,
                    min_angle=-90,
                    max_angle=90,
                    initial_angle=None,
                    min_pulse_width=0.001,
                    max_pulse_width=0.002,
                )
            prior_angle = None
            while not self.stop.is_set():
                now = time.monotonic()
                with self.lock:
                    ctl.target = self.target_id
                    people = (
                        self.people
                        if ctl.target is not None and now - self.seen <= 2
                        else []
                    )
                    width = self.width
                    freeze = any(p["label"] == "Abnormal" for p in people)
                pause = freeze or any(
                    e["kind"] == "red" and e["ack"] is None
                    for e in self.store.events(active=True)
                )
                state = ctl.step(people, width, now - prev, pause)
                prev = now
                if servo and state == "tracking" and ctl.angle != prior_angle:
                    servo.angle = ctl.angle
                    prior_angle = ctl.angle
                with self.lock:
                    self.devices["servo"] = state
                    self.live.update(angle=round(ctl.angle, 1), target=ctl.target)
                self.stop.wait(0.12)
        finally:
            if servo:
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
