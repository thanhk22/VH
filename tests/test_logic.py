import threading
import time
import numpy as np
import pytest
from ai.integrity import verify_weights
from ai.t64.features import window_features
from database.store import Store
from services.alarms import Episode, alarm_kind
from services.emailer import deliver_one


def test_preprocessor_and_checkpoint():
    verify_weights()
    sample = np.arange(15 * 17 * 3, dtype=np.float32).reshape(15, 17, 3)
    tensor = window_features(np.repeat(sample[:1], 64, axis=0))
    assert tensor.shape == (64, 277) and np.isfinite(tensor).all()


def test_episode_priority_ack_dedup_retry(tmp_path):
    store = Store(tmp_path / "db")
    import json

    with store.open() as c:
        cfg = store.settings() | {"recipient": "family@example.org"}
        c.execute("UPDATE settings SET body=?", (json.dumps(cfg),))
        uid = c.execute(
            "INSERT INTO users VALUES(NULL,'a','b','1','u','h','admin')"
        ).lastrowid
    red = Episode(store, "red", False)
    red.update(True, 9, 0, "fall")
    red.update(True, 10, 0, "fall")
    assert alarm_kind(store.events(active=True)) == "red"
    eid = store.events()[0]["id"]
    assert store.acknowledge(eid, uid)
    assert alarm_kind(store.events(active=True)) is None
    red.update(None, 11, 0, "")
    red.update(True, 12, 0, "fall")
    assert len(store.events()) == 1
    red.update(False, 13, 0, "")
    red.update(False, 15, 0, "")
    red.update(False, 16, 0, "")
    red.update(True, 17, 0, "second")
    assert len(store.events()) == 2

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
    assert len(sent) == len(set(sent)) == 4 and failed["msg_id"] in sent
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


def test_real_onnx_models():
    from ai.pipeline import Pipeline
    from ai.t64.check import check
    pipe = Pipeline()
    check(pipe.vision, pipe.classifier)
    assert pipe.process(np.zeros((480,640,3), np.uint8), .85, 0) == []


