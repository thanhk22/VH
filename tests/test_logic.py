import threading
import time
from types import SimpleNamespace
import numpy as np
import pytest
from ai.actions import TrackActions, verify_weights
from ai.action_preprocessor import SkeletonPreprocessor
from hardware.max30100 import PulseWindow, RATE
from hardware.servo import ServoControl
from database.store import Store
from services.alarms import Episode, alarm_kind
from services.emailer import deliver_one


def test_preprocessor_and_checkpoint():
    verify_weights()
    sample = np.arange(15 * 17 * 3, dtype=np.float32).reshape(15, 17, 3)
    tensor = SkeletonPreprocessor().process_window(sample)
    assert tensor.dtype == np.float32 and tensor.shape == (1, 64, 277)
    assert np.isfinite(tensor).all()


def test_track_isolation_stride_and_threshold():
    calls = []

    def predict(window):
        calls.append([p[0, 0] for p in window])
        return 0.42

    bank = TrackActions(predict)
    for i in range(15):
        for tid in (1, 2):
            item = np.full((17, 3), tid, dtype=np.float32)
            result = bank.observe(tid, item, i * 0.05, 0.4)
    assert calls == [[1] * 15, [2] * 15]
    assert result == ("Abnormal", 0.42, 0.42)
    assert bank.observe(2, item, 0.8, 0.7)[:2] == ("Normal", pytest.approx(0.58))
    assert len(calls) == 2
    assert bank.observe(2, item * 0, 0.9, 0.5)[0] == "Unknown"
    bank.expire(3)
    assert not bank.clips
    with pytest.raises(ValueError):
        bank.observe(1, np.ones((18, 3)), 4, 0.5)


def test_ppg_quality_contact_and_rate():
    w = PulseWindow(4500, 110, 25)
    t = np.arange(800) / RATE
    pulse = np.sin(2 * np.pi * 1.25 * t)
    w.add(np.c_[20000 + 400 * pulse, 20000 + 200 * pulse])
    q, bpm, spo2 = w.measure()
    assert q == "ok" and abs(bpm - 75) < 2 and abs(spo2 - 97.5) < 1
    w.add([(50, 30)])
    assert w.measure() == ("no_contact", None, None)
    w.add([(20000, 20000)] * 800)
    assert w.measure() == ("poor_signal", None, None)
    w.add([(65535, 50000)])
    assert w.measure()[0] == "poor_signal"


def test_servo_lock_recovery_pause_and_clamp():
    cfg = SimpleNamespace(dead=0.1, speed=20, direction=1, servo_min=-10, servo_max=10)
    ctl = ServoControl(cfg)
    target = {"id": 7, "box": [80, 1, 100, 99]}
    other = {"id": 8, "box": [0, 1, 20, 99]}
    assert ctl.step([target, other], 100, 0.1, False) == "tracking"
    assert 0 < ctl.angle <= 2
    a = ctl.angle
    assert ctl.step([other], 100, 0.2, False) == "lost"
    assert ctl.angle == a and ctl.target == 7
    assert ctl.step([other, target], 100, 0.1, True) == "paused"
    assert ctl.angle == a
    for i in range(40):
        ctl.step([other, target], 100, 0.1, False)
    assert ctl.angle == 10
    ctl.step([dict(target, box=[40, 0, 60, 100])], 100, 1, False)
    assert ctl.angle == 10


def test_episode_priority_ack_dedup_retry(tmp_path):
    store = Store(tmp_path / "db")
    import json

    with store.open() as c:
        cfg = store.settings() | {"recipient": "family@example.org"}
        c.execute("UPDATE settings SET body=?", (json.dumps(cfg),))
        uid = c.execute(
            "INSERT INTO users VALUES(NULL,'a','b','1','u','h','admin')"
        ).lastrowid
    orange = Episode(store, "orange", False)
    for t, a in [(0, True), (1, None), (2, True), (3, True), (7, True), (8, True)]:
        orange.update(a, t, 2, "test")
    assert store.events() == []
    orange.update(True, 9, 2, "test")
    assert alarm_kind(store.events(active=True)) == "orange"
    red = Episode(store, "red", False)
    red.update(True, 9, 0, "fall")
    red.update(True, 10, 0, "fall")
    assert alarm_kind(store.events(active=True)) == "red"
    eid = store.events()[0]["id"]
    assert store.acknowledge(eid, uid)
    assert alarm_kind(store.events(active=True)) == "orange"
    red.update(None, 11, 0, "")
    red.update(True, 12, 0, "fall")
    assert len(store.events()) == 2
    red.update(False, 13, 0, "")
    red.update(False, 15, 0, "")
    red.update(False, 16, 0, "")
    red.update(True, 17, 0, "second")
    assert len(store.events()) == 3

    def network_failure(job):
        raise OSError("offline")

    assert deliver_one(store, network_failure)
    with store.open() as c:
        failed = c.execute("SELECT * FROM mail WHERE attempts=1").fetchone()
        assert failed["sent"] is None and failed["due"] > time.time()
        c.execute("UPDATE mail SET due=0")
    sent = []
    restarted = Store(tmp_path / "db")
    while deliver_one(restarted, lambda job: sent.append(job["msg_id"])):
        pass
    assert len(set(sent)) == 3 and failed["msg_id"] in sent
    assert not deliver_one(store, lambda job: pytest.fail("duplicate"))


def test_atomic_episode_creation(tmp_path):
    store = Store(tmp_path / "race")
    ids = []
    threads = [
        threading.Thread(
            target=lambda: ids.append(store.start_event("red", "test", True))
        )
        for i in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ids) == 8 and len(set(ids)) == 1


def test_real_checkpoint_forward():
    torch = pytest.importorskip("torch")
    from ai.actions import StageOne

    torch.set_num_threads(1)
    model = StageOne()
    points = np.arange(51, dtype=np.float32).reshape(17, 3)
    assert 0 <= model([points] * 15) <= 1


def test_real_pipeline():
    pytest.importorskip("mmdet")
    import cv2, matplotlib
    from pathlib import Path
    from ai.pipeline import Pipeline

    img = cv2.imread(
        str(Path(matplotlib.get_data_path()) / "sample_data" / "grace_hopper.jpg")
    )
    pipe = Pipeline()
    assert pipe.process(np.zeros_like(img), 0.35, 0) == []
    ids = []
    for i in range(18):
        people = pipe.process(img, 0.35, (i + 1) / 10)
        if people:
            ids.append(people[0]["id"])
    assert len(set(ids)) == 1 and len(ids) >= 15
    assert len(people[0]["points"]) == 17
    assert (
        people[0]["label"] in ("Abnormal", "Normal")
        and 0 <= people[0]["confidence"] <= 1
    )


def test_gradual_baseline_and_sudden_change():
    from services.alarms import VitalTrend
    from database.store import DEFAULTS

    t = VitalTrend()
    for i in range(12):
        assert t.observe("ok", 65, 98, i, DEFAULTS)[0] is False
    for i in range(12, 25):
        assert t.observe("ok", 95, 94, i, DEFAULTS)[0] is True
    assert t.observe("no_contact", None, None, 25, DEFAULTS)[0] is None
    assert t.observe("ok", 95, 94, 26, DEFAULTS)[0] is False


def test_fifo_registers_and_ir_red_order(monkeypatch):
    smbus2 = pytest.importorskip("smbus2")
    from hardware.max30100 import MAX30100

    class Bus:
        def __init__(self):
            self.writes = []
            self.closed = False
            self.overflow = 0

        def read_byte_data(self, addr, reg):
            assert addr == 0x57
            return 0x11 if reg == 255 else 0

        def write_byte_data(self, addr, reg, val):
            self.writes.append((reg, val))

        def read_i2c_block_data(self, addr, reg, length):
            assert (addr, reg, length) == (0x57, 2, 3)
            return [0, self.overflow, 15]

        def i2c_rdwr(self, reg, out):
            assert bytes(reg) == b"\x05" and out.len == 4
            import ctypes

            ctypes.memmove(out.buf, b"\x12\x34\xab\xcd", 4)

        def close(self):
            self.closed = True

    bus = Bus()
    monkeypatch.setattr(smbus2, "SMBus", lambda n: bus)
    dev = MAX30100(1)
    assert dev.samples().tolist() == [[4660, 43981]]
    assert (7, 0x47) in bus.writes and (6, 3) in bus.writes
    bus.overflow = 1
    with pytest.raises(OSError):
        dev.samples()
    dev.close()
    assert bus.closed and bus.writes[-1] == (6, 0x80)
