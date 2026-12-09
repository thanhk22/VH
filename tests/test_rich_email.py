import json
import time
from email import policy
from email.parser import BytesParser
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from database.store import Store
from services.emailer import build_message, deliver_one, IMAGE_TTL, smtp_send
from services.email_snapshot import capture_snapshot
from services.runtime import Runtime
from services.alarms import Episode


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv('SMTP_FROM', 'sender@example.org')
    monkeypatch.setenv('VH_EMAIL_IMAGE_RED', '1')
    monkeypatch.setenv('VH_EMAIL_IMAGE_ORANGE', '0')
    monkeypatch.setenv('VH_EMAIL_IMAGE_ALL_USERS', '0')
    s = Store(tmp_path / 'db')
    settings = s.settings() | {'recipient': 'family@example.org', 'fall_model': 'fsacnn_t64'}
    with s.open() as db:
        db.execute('UPDATE settings SET body=?', (json.dumps(settings),))
        db.execute("INSERT INTO users VALUES(NULL,'viewer','other@example.org','1','user','hash','viewer')")
    return s


def photo():
    return capture_snapshot(np.zeros((480, 640, 3), np.uint8), time.monotonic())


def drain(store):
    jobs = []
    while deliver_one(store, jobs.append):
        pass
    return {j['recipient']: j for j in jobs}


def test_inline_mime_and_authorized_recipient(store):
    snap = photo()
    store.start_event('red:session:1', 'ID 1 · P(Fall) 89% <script>test</script>', snapshot=snap)
    jobs = drain(store)
    assert jobs['other@example.org']['jpeg'] is None
    job = jobs['family@example.org']
    assert job['jpeg'] == snap[0]
    msg = BytesParser(policy=policy.default).parsebytes(build_message(job).as_bytes())
    assert msg.get_content_type() == 'multipart/alternative'
    html = msg.get_body(('html',)).get_content()
    assert '&lt;script&gt;' in html and '<script>' not in html
    assert '89%' in html and 'cid:' in html and 'style=' in html
    image = next(p for p in msg.walk() if p.get_content_type() == 'image/jpeg')
    assert image.get_content_disposition() == 'inline'
    assert 'cid:' + image['Content-ID'][1:-1] in html
    assert image.get_payload(decode=True) == snap[0]
    assert msg.get_body(('plain',)).get_content()
    with store.open() as db:
        assert not db.execute('SELECT * FROM event_email_images').fetchall()
    assert 'jpeg' not in store.events()[0]


def test_retry_preserves_exact_photo(store):
    snap = photo()
    store.start_event('red', 'fall', snapshot=snap)
    def fail(job):
        raise OSError('offline')
    assert deliver_one(store, fail)
    with store.open() as db:
        db.execute('UPDATE mail SET due=0')
    jobs = drain(Store(store.path))
    assert jobs['family@example.org']['jpeg'] == snap[0]


def test_expired_photo_still_sends_text(store):
    snap = photo()
    store.start_event('red', 'fall', snapshot=(snap[0], time.time()-IMAGE_TTL-1))
    jobs = drain(store)
    assert all(j['jpeg'] is None for j in jobs.values())
    with store.open() as db:
        assert not db.execute('SELECT * FROM event_email_images').fetchall()


def test_simulation_and_duplicate(store):
    store.start_event('red', 'sim', True, snapshot=photo())
    assert drain(store) == {}
    store.end_event('red')
    a = store.start_event('red', 'first', snapshot=photo())
    b = store.start_event('red', 'duplicate', snapshot=photo())
    assert a == b and len(drain(store)) == 2


def test_no_relative_no_image(store):
    with store.open() as db:
        cfg = store.settings() | {'recipient': ''}
        db.execute('UPDATE settings SET body=?', (json.dumps(cfg),))
    store.start_event('red', 'fall', snapshot=photo())
    assert drain(store)['other@example.org']['jpeg'] is None


def runtime(store, tmp_path):
    return Runtime(SimpleNamespace(data=tmp_path,width=640,mode='live',sim=False), store)


def test_red_uses_exact_inference_frame(store,tmp_path):
    r = runtime(store,tmp_path)
    frame = np.zeros((480,640,3), np.uint8)
    now = time.monotonic()
    r.raw = (2,0,now,np.full_like(frame,255))
    r.update_falls([dict(id=1,label='FALL',abnormal=.89)], now, {}, frame=frame, epoch=0)
    j = drain(store)['family@example.org']
    decoded = cv2.imdecode(np.frombuffer(j['jpeg'],np.uint8),cv2.IMREAD_COLOR)
    assert decoded.mean() == 0


def test_pending_only_not_mislabeled(store,tmp_path):
    r = runtime(store,tmp_path)
    r.update_falls([], time.monotonic(), {}, pending=[dict(id=1,label='FALL',abnormal=.9)],
                   frame=np.zeros((10,10,3),np.uint8),epoch=0)
    assert drain(store)['family@example.org']['jpeg'] is None


def test_test_alert_and_freshness(store,tmp_path,monkeypatch):
    r = runtime(store,tmp_path)
    r.raw = (1,0,time.monotonic()-10,np.zeros((10,10,3),np.uint8))
    assert r.email_snapshot('test_red') is None
    r.raw = (2,0,time.monotonic(),np.zeros((10,10,3),np.uint8))
    assert r.email_snapshot('orange') is None
    store.queue_test_alert('red',1,snapshot=r.email_snapshot('test_red'))
    msg = build_message(drain(store)['family@example.org'])
    assert '[Kiểm thử]' in msg['Subject']
    assert 'Không phải sự kiện sức khỏe thật' in msg.get_body(('plain',)).get_content()
    monkeypatch.setenv('VH_EMAIL_IMAGE_ORANGE','1')
    assert r.email_snapshot('orange') is not None


def test_orange_snapshot_lazy(store):
    e = Episode(store,'orange',False)
    calls = []
    def snap():
        calls.append(1)
        return photo()
    e.update(True,0,1,'BPM 115 · SpO₂ 89%',snapshot_factory=snap)
    e.update(True,1,1,'BPM 115 · SpO₂ 89%',snapshot_factory=snap)
    e.update(True,2,1,'BPM 115 · SpO₂ 89%',snapshot_factory=snap)
    assert calls == [1]
    msg = build_message(drain(store)['family@example.org'])
    assert 'BPM 115' in msg.get_body(('plain',)).get_content()
    assert '#9a3412' in msg.get_body(('html',)).get_content()


def test_jpeg_size():
    img = np.random.default_rng(2).integers(0,256,(1080,1920,3),dtype=np.uint8)
    data,_ = capture_snapshot(img,time.monotonic())
    assert len(data)<=256*1024
    h,w = cv2.imdecode(np.frombuffer(data,np.uint8),1).shape[:2]
    assert w<=640 and h<=480


def test_smtp_mock(store,monkeypatch):
    import services.emailer as mail
    store.start_event('red','fall',snapshot=photo())
    job = drain(store)['family@example.org']
    monkeypatch.setenv('SMTP_HOST','smtp.example.org')
    monkeypatch.setenv('SMTP_TLS','starttls')
    monkeypatch.setenv('SMTP_USER','sender@example.org')
    monkeypatch.setenv('SMTP_PASSWORD','dummy')
    calls=[]
    class SMTP:
        def __init__(self,*a,**kw): pass
        def __enter__(self): return self
        def __exit__(self,*a): pass
        def starttls(self,**kw): calls.append('tls')
        def login(self,*a): calls.append('login')
        def send_message(self,msg): calls.append(msg.get_content_type())
    monkeypatch.setattr(mail.smtplib,'SMTP',SMTP)
    smtp_send(job)
    assert calls == ['tls','login','multipart/alternative']


def test_migrate_existing_db_preserves_queue(store):
    eid = store.start_event('red','old event')
    with store.open() as db:
        db.execute('DROP TABLE event_email_images')
    reopened = Store(store.path)
    assert reopened.events()[0]['id'] == eid
    assert len(drain(reopened)) == 2


def test_disabled_red_still_queues_mail(store,tmp_path,monkeypatch):
    monkeypatch.setenv('VH_EMAIL_IMAGE_RED','0')
    r = runtime(store,tmp_path)
    r.update_falls([dict(id=1,label='FALL',abnormal=.89)], time.monotonic(), {},
                   frame=np.zeros((10,10,3),np.uint8),epoch=0)
    assert drain(store)['family@example.org']['jpeg'] is None


@pytest.mark.parametrize('kind', ['red', 'orange', 'test_red', 'test_orange'])
def test_all_recipients_get_same_image(store, monkeypatch, kind):
    monkeypatch.setenv('VH_EMAIL_IMAGE_ALL_USERS', '1')
    snap = photo()
    store.start_event(kind, 'alert', snapshot=snap)
    jobs = []
    assert deliver_one(store, jobs.append)
    with store.open() as db:
        assert db.execute('SELECT count(*) FROM event_email_images').fetchone()[0] == 1
    jobs += list(drain(store).values())
    assert {j['recipient'] for j in jobs} == {'family@example.org','other@example.org'}
    for job in jobs:
        assert job['jpeg'] == snap[0]
        msg = build_message(job)
        assert next(p for p in msg.walk() if p.get_content_type() == 'image/jpeg').get_payload(decode=True) == snap[0]
    with store.open() as db:
        assert db.execute('SELECT count(*) FROM event_email_images').fetchone()[0] == 0


def test_all_users_retry_and_frozen_queue(store, monkeypatch):
    monkeypatch.setenv('VH_EMAIL_IMAGE_ALL_USERS', '1')
    snap = photo()
    store.start_event('red','fall',snapshot=snap)
    def fail(job):
        raise OSError('offline')
    assert deliver_one(store,fail)
    jobs = drain(store)
    assert len(jobs) == 1 and next(iter(jobs.values()))['jpeg'] == snap[0]
    with store.open() as db:
        db.execute('UPDATE mail SET due=0 WHERE sent IS NULL')
        db.execute("INSERT INTO users VALUES(NULL,'late','late@example.org','1','late','hash','viewer')")
    monkeypatch.setenv('VH_EMAIL_IMAGE_ALL_USERS', '0')
    pending = drain(Store(store.path))
    assert len(pending) == 1 and next(iter(pending.values()))['jpeg'] == snap[0]
    assert 'late@example.org' not in pending
    with store.open() as db:
        assert not db.execute('SELECT * FROM event_email_images').fetchall()


def test_all_users_no_family(store,monkeypatch):
    monkeypatch.setenv('VH_EMAIL_IMAGE_ALL_USERS', '1')
    with store.open() as db:
        cfg=json.loads(db.execute('SELECT body FROM settings').fetchone()[0])
        cfg['recipient']=''
        db.execute('UPDATE settings SET body=?',(json.dumps(cfg),))
    snap=photo()
    store.start_event('red','fall',snapshot=snap)
    assert drain(store)['other@example.org']['jpeg']==snap[0]


def test_legacy_image_authorization_is_not_expanded(store,monkeypatch):
    snap=photo()
    store.start_event('red','old',snapshot=snap)
    with store.open() as db:
        db.execute('DROP TABLE event_email_all_users')
    monkeypatch.setenv('VH_EMAIL_IMAGE_ALL_USERS','1')
    jobs=drain(Store(store.path))
    assert jobs['family@example.org']['jpeg']==snap[0]
    assert jobs['other@example.org']['jpeg'] is None
