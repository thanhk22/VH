import base64
import re
import time
from types import SimpleNamespace
import pytest
from app import create_app


@pytest.fixture
def app(tmp_path, monkeypatch):
    for key in ("SERVO_SIDE_DEG", "SERVO_PULSE_SECONDS", "SERVO_MIN_PULSE_US", "SERVO_MAX_PULSE_US"):
        monkeypatch.delenv(key, raising=False)
    c = SimpleNamespace(
        mode="simulation",
        sim=True,
        data=tmp_path,
        key="k" * 40,
        admin_code="a" * 32,
        viewer_code="v" * 32,
        fps=12,
        width=320,
        height=240,
        threads=1,
        contact=4500,
        intercept=110,
        slope=25,
        dead=0.1,
        speed=20,
        direction=1,
        servo_min=-55,
        servo_max=55,
    )
    a = create_app(c)
    a.config["TESTING"] = True
    return a


def csrf(client, path="/login"):
    page = client.get(path)
    return re.search(r'<meta name="csrf-token" content="([^"]+)', page.text).group(1)


def register(client, role):
    return client.post(
        "/register",
        data=dict(
            name="Người " + role,
            email=role + "@example.org",
            username=role,
            phone="0901234567",
            password="example-pass-123",
            invite=("a" if role == "admin" else "v") * 32,
            csrf_token=csrf(client, "/register"),
        ),
    )


def signin(client, role):
    register(client, role)
    assert (
        client.post(
            "/login",
            data=dict(
                username=role, password="example-pass-123", csrf_token=csrf(client)
            ),
        ).status_code
        == 302
    )
    return {"X-CSRFToken": csrf(client, "/")}


def test_access_sessions_and_socket(app):
    c = app.test_client()
    for path in ["/", "/api/state", "/api/frame", "/api/history", "/profile"]:
        assert c.get(path).status_code == 302
    io = app.extensions["socketio"]
    assert not io.test_client(app, flask_test_client=c).is_connected()
    assert c.post("/register", data={}).status_code == 400
    headers = signin(c, "viewer")
    assert c.get("/api/state").status_code == 200
    assert not io.test_client(
        app, flask_test_client=c, auth={"csrf": "bad"}
    ).is_connected()
    socket = io.test_client(
        app, flask_test_client=c, auth={"csrf": headers["X-CSRFToken"]}
    )
    assert socket.is_connected()
    assert c.post("/api/settings", json={}, headers=headers).status_code == 403
    assert c.post("/api/events/1/ack", headers=headers).status_code == 403
    assert c.post("/api/servo/pan", json={"direction":"up"}, headers=headers).status_code == 400
    assert c.post("/api/servo/pan", json={"direction":"left"}).status_code == 400
    app.extensions["vital"].pan_ready = True
    assert c.post("/api/servo/pan", json={"direction":"left"}, headers=headers).json["goal"] == -45
    assert c.post("/api/servo/pan", json={"direction":"right"}, headers=headers).status_code == 409
    runtime = app.extensions["vital"]
    runtime.pan_pending = False
    runtime.pan_settled = 0
    assert c.post("/api/servo/pan", json={"direction":"left"}, headers=headers).status_code == 400
    assert c.post("/api/servo/pan", json={"direction":"right"}, headers=headers).json["goal"] == 0
    for bad in (True, "45", 12, None, []):
        assert c.post("/api/servo/pan", json={"angle":bad}, headers=headers).status_code == 400
    assert c.get("/api/state").json["pan_goal"] == 0
    old = c.get_cookie("session").value
    c.post("/logout", headers=headers)
    c.set_cookie("session", old)
    assert c.get("/api/frame").status_code == 302
    socket.disconnect()


def test_admin_profile_settings_ack(app):
    c = app.test_client()
    headers = signin(c, "admin")
    cfg = c.get("/api/state").json["settings"]
    assert c.post("/api/settings", json=cfg).status_code == 400
    for bad in [{"threshold": 1.5}, {"bpm_low": 135}, {"recipient": "x\nfoo@bad.com"}]:
        assert (
            c.post("/api/settings", json=cfg | bad, headers=headers).status_code == 400
        )
    cfg.update(threshold=0.8, recipient="family@example.org")
    assert c.post("/api/settings", json=cfg, headers=headers).status_code == 200
    assert app.extensions["store"].settings() == cfg
    store = app.extensions["store"]
    eid = store.start_event("orange", "Test", sim=True)
    assert c.post(f"/api/events/{eid}/ack", headers=headers).status_code == 200
    assert c.get("/api/state").json["events"][0]["actor_name"] == "Người admin"
    assert (
        c.post(
            "/profile",
            headers=headers,
            data=dict(
                name="Mai",
                phone="0912345678",
                email="mai@example.org",
                username="admin",
                password="stronger-pass-456",
                current_password="example-pass-123",
            ),
        ).status_code
        == 302
    )
    with store.open() as conn:
        row = conn.execute("SELECT * FROM users").fetchone()
        assert row["password"] != "stronger-pass-456" and row["password"].startswith(
            "scrypt:"
        )
        assert row["name"] == "Mai"
        assert conn.execute("SELECT count(*) FROM mail").fetchone()[0] == 0


def test_simulation_workers(app):
    r = app.extensions["vital"]
    r.started = time.monotonic() - 35
    r.start()
    try:
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline:
            s = r.snapshot()
            if (
                s["active"]
                and s["devices"]["servo"] == "Điều khiển tay"
                and s["devices"]["buzzer"] == "red"
                and r.image
            ):
                break
            time.sleep(0.1)
        assert s["mode"] == "simulation" and s["bpm"] is not None
        assert s["devices"]["servo"] == "Điều khiển tay" and s["devices"]["buzzer"] == "red"
        assert s["active"][0]["kind"] == "red"
        assert base64.b64decode(r.image["jpeg"]).startswith(b"\xff\xd8")
        assert r.image["tracks"][0]["id"] == 1
        assert s["angle"] == 0
        while r.snapshot()["pan_moving"] and time.monotonic() < deadline:
            time.sleep(.05)
        r.pan("right")
        deadline = time.monotonic() + 4
        while r.snapshot()["angle"] != 45 and time.monotonic() < deadline:
            time.sleep(.05)
        assert r.snapshot()["angle"] == 45
    finally:
        r.close()
    assert all(not t.is_alive() for t in r.threads)


def test_live_camera_failure_never_uses_demo(app, monkeypatch):
    import cv2
    from services import demo

    runtime = app.extensions["vital"]
    runtime.cfg.sim = False
    runtime.cfg.cam = 0

    class Closed:
        def isOpened(self):
            return False

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda index: Closed())
    monkeypatch.setattr(
        demo, "frame_at", lambda *a: pytest.fail("Live worker attempted simulation")
    )
    with pytest.raises(OSError):
        runtime.camera()
    assert runtime.image is None and runtime.raw is None


def test_falls_are_separate_episodes(app):
    runtime = app.extensions["vital"]
    recovery = {}
    people = [dict(id=i, label="FALL", abnormal=.93) for i in (1, 2)]
    runtime.update_falls(people[:1], 0, recovery)
    runtime.update_falls(people, 1, recovery)
    runtime.update_falls(people, 2, recovery)
    events = runtime.store.events(active=True)
    assert len(events) == 2 and all(e["kind"] == "red" for e in events)
    people[0]["label"] = "NORMAL"
    for sec in range(3, 7):
        runtime.update_falls(people, sec, recovery)
    assert len(runtime.store.events(active=True)) == 2  # no auto-clear before ack
    with runtime.store.open() as db:
        uid = db.execute("INSERT INTO users VALUES(NULL,'a','a@example.org','1','u','h','admin')").lastrowid
    event = next(e for e in events if e["detail"].startswith("ID 1"))
    assert runtime.store.acknowledge(event["id"], uid)
    for sec in range(7, 11):
        runtime.update_falls(people, sec, recovery)
    assert [e["detail"] for e in runtime.store.events(active=True)] == ["ID 2 · P(Fall) 93.0%"]


def test_laptop_camera_switch(app):
    from PIL import Image
    from io import BytesIO
    c = app.test_client()
    headers = signin(c, "admin")
    r = app.extensions["vital"]
    r.cfg.sim = False
    reply = c.post("/api/camera/source", json={"source":"laptop"}, headers=headers)
    upload_headers = dict(headers, **{"X-Camera-Token":reply.json["token"]})
    buf = BytesIO()
    Image.new("RGB", (64, 48), (255,0,0)).save(buf, format="JPEG")
    def upload(h):
        return c.post("/api/camera/laptop-frame", data=buf.getvalue(),
                      headers=h, content_type="image/jpeg")
    assert upload(headers).status_code == 409
    assert upload(upload_headers).status_code == 204
    assert r.raw[3].shape == (48,64,3) and r.raw[3][0,0,2] > 250
    assert c.post("/api/camera/source", json={"source":"pi"}, headers=headers).status_code == 200
    assert r.raw is None and upload(upload_headers).status_code == 409
