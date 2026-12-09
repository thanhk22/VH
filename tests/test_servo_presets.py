import sys
import time
import threading
from types import SimpleNamespace

import pytest

from services.runtime import Runtime, PanBusy


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    for key in ('SERVO_SIDE_DEG', 'SERVO_PULSE_SECONDS', 'SERVO_MIN_PULSE_US', 'SERVO_MAX_PULSE_US'):
        monkeypatch.delenv(key, raising=False)
    cfg = SimpleNamespace(data=tmp_path, width=640, sim=True, mode='simulation',
                          servo_min=-90, servo_max=90, direction=1, speed=90, servo_pin=12)
    store = SimpleNamespace(settings=lambda: {}, events=lambda **kwargs: [])
    r = Runtime(cfg, store)
    r.pan_ready = True
    return r


def unlock(r):
    r.pan_pending = False
    r.pan_settled = 0


def test_three_positions_and_boundaries(runtime):
    r = runtime
    assert r.pan_positions() == [-45, 0, 45]
    assert r.pan('left') == -45
    unlock(r)
    with pytest.raises(ValueError): r.pan('left')
    assert r.pan('right') == 0
    unlock(r)
    assert r.pan('right') == 45
    unlock(r)
    with pytest.raises(ValueError): r.pan('right')
    assert r.pan('left') == 0


@pytest.mark.parametrize('bad', [True, '45', 'up', 10, None, [], float('nan'), 90])
def test_invalid_commands(runtime, bad):
    with pytest.raises(ValueError): runtime.pan(bad)
    assert runtime.pan_goal == 0


def test_busy_and_snapshot(runtime):
    r = runtime
    assert r.pan('left') == -45
    assert r.snapshot()['pan_moving']
    with pytest.raises(PanBusy): r.pan('right')
    r.pan_pending = False
    r.pan_settled = time.monotonic() + 2
    with pytest.raises(PanBusy): r.pan('right')
    unlock(r)
    assert not r.snapshot()['pan_moving']
    assert r.pan('right') == 0


def test_limits_reverse(runtime):
    r = runtime
    r.pan_side = 90
    r.cfg.servo_min, r.cfg.servo_max = -55, 90
    assert r.pan_positions() == [0, 90]
    r.cfg.direction = -1
    assert r.pan_positions() == [-90, 0]
    with pytest.raises(ValueError): r.pan('right')
    assert r.pan('left') == -90


def test_camera_and_ready_guards(runtime):
    r = runtime
    r.pan_ready = False
    with pytest.raises(RuntimeError): r.pan('right')
    r.pan_ready = True
    r.publisher = 'laptop'
    with pytest.raises(RuntimeError): r.pan('right')
    r.publisher = None
    r.stop.set()
    with pytest.raises(RuntimeError): r.pan('right')


def test_worker_pulse_detach_and_cooldown(runtime, monkeypatch):
    r = runtime
    commands = []
    class Servo:
        def __init__(self, pin, **kwargs):
            assert pin == 12
            assert kwargs['initial_angle'] is None
            assert kwargs['min_angle'] == -90 and kwargs['max_angle'] == 90
        @property
        def angle(self):
            return None
        @angle.setter
        def angle(self, a):
            commands.append(('angle', a, time.monotonic()))
        def detach(self):
            commands.append(('detach', None, time.monotonic()))
        def close(self):
            commands.append(('close', None, time.monotonic()))
    monkeypatch.setitem(sys.modules, 'gpiozero', SimpleNamespace(AngularServo=Servo))
    r.cfg.sim = False
    r.cfg.direction = -1
    r.pan_ready = False
    t = threading.Thread(target=r.servo)
    t.start()
    def wait_for(f):
        end = time.monotonic() + 4
        while not f() and time.monotonic() < end:
            time.sleep(.01)
        assert f()
    try:
        wait_for(lambda: r.pan_ready)
        assert [(k,a) for k,a,_ in commands] == [('angle',0),('detach',None)]
        assert commands[1][2] - commands[0][2] >= .09
        assert r.pan_settled - commands[1][2] >= 1.99
        with pytest.raises(PanBusy): r.pan('right')
        wait_for(lambda: not r.snapshot()['pan_moving'])
        r.pan('right')
        with pytest.raises(PanBusy): r.pan('left')
        wait_for(lambda: r.live['angle'] == 45)
        assert [(k,a) for k,a,_ in commands] == [('angle',0),('detach',None),('angle',-45),('detach',None)]
        assert commands[3][2] - commands[2][2] >= .09
        assert r.pan_settled - commands[3][2] >= 1.99
        wait_for(lambda: not r.snapshot()['pan_moving'])
        assert len(commands) == 4  # no PWM reissue while waiting
        r.pan('left')
        wait_for(lambda: r.live['angle'] == 0)
        assert [(k,a) for k,a,_ in commands[-2:]] == [('angle',0),('detach',None)]
    finally:
        r.stop.set(); t.join(3)
    assert not t.is_alive()
    assert not r.pan_ready


def test_two_concurrent_clients(runtime):
    barrier = threading.Barrier(3)
    outcomes = []
    def submit(direction):
        barrier.wait()
        try:
            runtime.pan(direction)
            outcomes.append('accepted')
        except PanBusy:
            outcomes.append('busy')
    clients = [threading.Thread(target=submit, args=(d,)) for d in ('left','right')]
    for client in clients: client.start()
    barrier.wait()
    for client in clients: client.join(2)
    assert sorted(outcomes) == ['accepted','busy']
