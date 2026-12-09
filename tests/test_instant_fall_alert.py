"""Alert dispatch and image provenance, with no real GPIO or SMTP."""
import threading
import time
from types import SimpleNamespace
import sys

import cv2
import numpy as np

from services import runtime as runtime_module
from tests.test_rich_email import store, runtime, drain


def fall(**kw):
    return dict(dict(id=7, label='FALL', abnormal=.93, confidence=.93,
                     predicted=False, box=[60, 80, 250, 180]), **kw)


def test_confirmed_frame_red_box_and_no_duplicate(store, tmp_path):
    r = runtime(store, tmp_path)
    frame = np.full((240, 320, 3), 40, np.uint8)
    now = time.monotonic()
    r.raw = (2, 0, now, np.full_like(frame, 220))
    recovery = {}
    for label in ('CHUA XAC NHAN', 'NORMAL'):
        r.update_falls([fall(label=label)], now, recovery, frame=frame, epoch=0)
    r.update_falls([fall(predicted=True)], now, recovery, frame=frame, epoch=0)
    assert not r.buzzer_wake.is_set() and not r.email_wake.is_set()
    assert not store.events()
    r.update_falls([fall()], now, recovery, frame=frame, epoch=0)
    assert r.buzzer_wake.is_set() and r.email_wake.is_set()
    r.buzzer_wake.clear(); r.email_wake.clear()
    r.update_falls([fall()], now+.1, recovery, frame=frame, epoch=0)
    assert not r.buzzer_wake.is_set() and not r.email_wake.is_set()
    assert len(store.events()) == 1
    jobs = drain(store)
    assert len(jobs) == 2
    job = jobs['family@example.org']
    assert '93.0%' in job['detail']
    img = cv2.imdecode(np.frombuffer(job['jpeg'], np.uint8), 1)
    assert abs(float(img[220, 300].mean())-40) < 5
    b,g,red = map(int,img[120,60]); assert red > max(b,g)+80
    assert np.all(frame==40)


def test_replay_only_uses_evidence_not_latest_frame(store, tmp_path):
    r = runtime(store, tmp_path)
    now = time.monotonic()
    source = np.full((240,320,3), 60, np.uint8)
    current = np.full_like(source, 220)
    r.update_falls([], now, {}, pending=[fall(evidence_frame=source, evidence_time=now-.4)],
                   frame=current, epoch=0)
    job = drain(store)['family@example.org']
    img = cv2.imdecode(np.frombuffer(job['jpeg'],np.uint8),1)
    assert abs(float(img[220,300].mean())-60)<5
    assert abs((job['started']-job['image_captured'])-.4)<.2


def test_stale_epoch_never_alerts(store, tmp_path):
    r = runtime(store, tmp_path)
    r.epoch = 1
    r.update_falls([fall()], time.monotonic(), {}, frame=np.zeros((240,320,3),np.uint8), epoch=0)
    assert not store.events() and not r.buzzer_wake.is_set() and not r.email_wake.is_set()


def test_workers_wake_and_buzzer_independent_of_smtp(store, tmp_path, monkeypatch):
    r = runtime(store, tmp_path)
    r.cfg.buzzer_pin = 23
    ringing, sending, release = (threading.Event() for _ in range(3))
    email_idle = threading.Event()
    class Pin:
        def __init__(self, *args, **kwargs): pass
        @property
        def value(self): return 0
        @value.setter
        def value(self, value):
            if value == .5: ringing.set()
        def close(self): pass
    monkeypatch.setitem(sys.modules,'gpiozero',SimpleNamespace(PWMOutputDevice=Pin))
    original_wait = r.email_wake.wait
    def observed_wait(timeout):
        email_idle.set()
        return original_wait(timeout)
    monkeypatch.setattr(r.email_wake,'wait',observed_wait)
    def fake_delivery(s):
        if not s.events(active=True): return False
        sending.set()
        release.wait(2)
        return False
    monkeypatch.setattr(runtime_module,'deliver_one',fake_delivery)
    threads = [threading.Thread(target=fn) for fn in (r.buzzer,r.email)]
    for thread in threads: thread.start()
    try:
        assert email_idle.wait(2)
        r.update_falls([fall()], time.monotonic(), {}, frame=np.zeros((240,320,3),np.uint8),epoch=0)
        assert sending.wait(.7), 'email should wake without one-second polling'
        assert ringing.wait(.7), 'SMTP must not block the buzzer'
    finally:
        r.stop.set(); release.set(); r.email_wake.set(); r.buzzer_wake.set()
        for thread in threads: thread.join(3)
