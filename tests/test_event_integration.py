"""Real decision/runtime logic, synthetic poses, no ONNX or physical hardware."""
from types import SimpleNamespace
import numpy as np
from ai.t64.decision import CameraTest
from ai.t64.motion_filter import MotionFilter
from ai.t64.features import window_features
from database.store import Store
from services.runtime import Runtime
from tests.test_motion_filter import example


class PoseSource:
    pose = None
    def keypoints(self, frame, box):
        return self.pose


class ScoreSource:
    score = .99
    def probability(self, poses):
        assert window_features(poses).shape == (64, 277)
        return self.score


def test_temporal_negative_cases():
    for seconds in (4., 5.):
        for fps in (2.5, 8, 20):
            motion = MotionFilter(temporal_scores=True)
            for i in range(int((seconds + 2)*fps)):
                t = i/fps
                p = np.clip((t-.6)/seconds, 0, 1)
                assert not motion.update(t, *example(p), True)
    for progress, upright in ((1, False), (0, True)):
        motion = MotionFilter(temporal_scores=True)
        for i in range(60):
            assert not motion.update(i/20, *example(progress, upright=upright), True)


def test_score_flicker_after_real_drop():
    old, new = MotionFilter(), MotionFilter(temporal_scores=True)
    for i in range(48):
        t = i/20
        pose, box = example(np.clip((t-1)/.45,0,1))
        # Two non-consecutive high observations after a real rapid descent.
        high = i in (36, 40)
        old.update(t, pose, box, high)
        new.update(t, pose, box, high)
    assert not old.confirmed and new.confirmed


def test_latched_event_survives_low_score_and_missing_pose():
    vision, classifier = PoseSource(), ScoreSource()
    gate = CameraTest(vision, classifier, .85)
    for i in range(45):
        vision.pose, box = example(np.clip((i/20-.8)/.45,0,1))
        label, score, _ = gate.step(None, i/20, box)
    assert label == 'FALL'
    classifier.score = .01
    label, score, _ = gate.step(None, 2.25, box)
    assert label == 'FALL' and score >= .85
    assert gate.miss('Mất dấu', 2.3)[0] == 'FALL'
    label, _, _ = gate.step(None, 2.4, box)
    assert label == 'FALL'


def test_missing_transition_is_not_fall():
    vision, classifier = PoseSource(), ScoreSource()
    gate = CameraTest(vision, classifier, .85)
    for i in range(12):
        vision.pose, box = example(0)
        gate.step(None, i/20, box)
    gate.miss('Mất dấu', .6)
    for i in range(18, 70):
        vision.pose, box = example(1)
        assert gate.step(None, i/20, box)[0] != 'FALL'


def test_red_persists_until_ack(tmp_path):
    store = Store(tmp_path/'db')
    cfg = SimpleNamespace(data=tmp_path, width=640, mode='simulation', sim=True)
    r = Runtime(cfg, store)
    recovery = {}
    fall = dict(id=1, label='FALL', abnormal=.95, predicted=False)
    r.update_falls([fall], 0, recovery)
    for i in range(1, 8):
        r.update_falls([dict(fall, label='NORMAL')], i, recovery)
    assert len(store.events(active=True)) == 1
    with store.open() as db:
        uid = db.execute("INSERT INTO users VALUES(NULL,'a','a@example.org','1','u','h','admin')").lastrowid
    assert store.acknowledge(store.events(active=True)[0]['id'], uid)
    for i in range(8, 12):
        r.update_falls([dict(fall, label='NORMAL')], i, recovery)
    assert not store.events(active=True)
    r.update_falls([dict(fall, predicted=True)], 12, recovery)
    assert not store.events(active=True)


def test_replay_confirmation_persisted_even_if_current_detection_missing(tmp_path):
    store = Store(tmp_path/'db')
    r = Runtime(SimpleNamespace(data=tmp_path,width=640,mode='simulation',sim=True), store)
    r.update_falls([], 1, {}, pending=[dict(id=3,label='FALL',abnormal=.91,predicted=False)])
    assert len(store.events(active=True)) == 1
