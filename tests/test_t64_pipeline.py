"""Deterministic exercise of the actual web-worker adapter (no camera required)."""
import numpy as np
import pytest
from ai import pipeline
from tests.test_motion_filter import example


@pytest.fixture(autouse=True)
def legacy_v3_scheduler(monkeypatch):
    # Retain the original V3 regressions; V4 scheduler has separate tests.
    monkeypatch.setenv("VH_LOW_FPS", "0")


class Trajectory:
    def __init__(self, threads):
        self.pose, self.box = example(0)
        self.count = 1

    def detections(self, frame):
        row = np.r_[self.box, .99]
        rows = [row]
        if self.count == 2:
            rows.append(np.r_[example(0)[1] + [250, 0, 250, 0], .99])
        return np.asarray(rows, np.float32)

    def keypoints(self, frame, box):
        return self.pose if box[0] < 250 else example(0)[0] + [250, 0, 0]


class Scorer:
    def __init__(self, threads):
        self.calls = 0

    def probability(self, poses):
        self.calls += 1
        assert 5 <= len(poses) <= 64
        assert np.shape(poses)[1:] == (17, 3)
        from ai.t64.features import window_features
        assert window_features(poses).shape == (64, 277)
        return .86


def test_alert_requires_motion_and_score(monkeypatch):
    monkeypatch.setattr(pipeline, "Vision", Trajectory)
    monkeypatch.setattr(pipeline, "FallClassifier", Scorer)
    monkeypatch.setattr(pipeline, "verify_weights", lambda: None)
    p = pipeline.Pipeline()
    image = np.zeros((480,640,3), np.uint8)
    def frame(i, threshold):
        return p.process(image, threshold, i/20)
    for i in range(4):
        assert frame(i, .85)[0]["confidence"] is None
    for i in range(4, 64):
        assert frame(i, .85)[0]["label"] == "CHUA XAC NHAN"
    assert frame(64, .90)[0]["label"] == "NORMAL"
    labels = []
    for i in range(65, 94):
        p.vision.pose, p.vision.box = example(min(1, (i-65)/8))
        labels.extend(t["label"] for t in frame(i, .85))
    assert "FALL" in labels
    p.vision.count = 2
    for i in range(94, 98):
        people = frame(i, .85)
    assert len(people) == 2
    assert people[0]["label"] == "FALL"
    assert people[1]["label"] == "Đang theo dõi"
    assert people[1]["confidence"] is None
    assert len(p.runners[people[0]["id"]].frames) == 64


def test_weak_detection_maintains_only_existing_track(monkeypatch):
    monkeypatch.setattr(pipeline, "Vision", Trajectory)
    monkeypatch.setattr(pipeline, "FallClassifier", Scorer)
    monkeypatch.setattr(pipeline, "verify_weights", lambda: None)
    p = pipeline.Pipeline()
    image = np.zeros((480, 640, 3), np.uint8)
    detections = p.vision.detections(image)
    p.vision.detections = lambda frame: detections
    first = p.process(image, .85, 0)[0]
    detections[:, 4] = .22
    second = p.process(image, .85, .1)[0]
    assert second["id"] == first["id"]
    assert len(p.runners[first["id"]].frames) == 2
    for weak in (.22, .43):
        p.reset()
        detections[:, 4] = weak
        assert not p.process(image, .85, .2)


def test_replay_uses_real_intermediate_observation(monkeypatch):
    class TimedVision(Trajectory):
        def detections(self, frame):
            _, box = example(np.clip((int(frame[0,0,0]) / 100 - .5)/.45, 0, 1))
            return np.asarray([np.r_[box,.99]],np.float32)
        def keypoints(self, frame, box):
            return example(np.clip((int(frame[0,0,0]) / 100 - .5)/.45, 0, 1))[0]
    monkeypatch.setattr(pipeline,'Vision',TimedVision)
    monkeypatch.setattr(pipeline,'FallClassifier',Scorer)
    monkeypatch.setattr(pipeline,'verify_weights',lambda:None)
    def frame(t):
        return np.full((480,640,3),round(t*100),np.uint8)
    outcomes = []
    for replay_enabled in (False, True):
        p = pipeline.Pipeline()
        p.replay_enabled = replay_enabled
        labels = []
        for t in (0,.1,.2,.3,.4,.5,.95,1.05,1.15,1.25,1.35,1.45):
            result = p.process(frame(t),.85,t,history=[(.72,frame(.72))])
            labels.extend(x['label'] for x in result)
        outcomes.append(('FALL' in labels,p.replay_count))
    assert outcomes == [(False,0),(True,1)]


def test_roi_redetect_requires_real_strong_local_detection(monkeypatch):
    from ai.t64.optical_tracker import FlowBox
    monkeypatch.setattr(pipeline,'Vision',Trajectory)
    monkeypatch.setattr(pipeline,'FallClassifier',Scorer)
    monkeypatch.setattr(pipeline,'verify_weights',lambda:None)
    p=pipeline.Pipeline()
    image=np.zeros((480,640,3),np.uint8)
    first=p.process(image,.85,0)[0]
    box=np.asarray(first['box'])
    # Real ROI inference returns crop-local coordinates, not a guessed bbox.
    estimate=FlowBox(tuple(box),20)
    origin=np.maximum(0,np.floor(box[:2]-.4*(box[2:]-box[:2])))
    found=np.r_[box-np.tile(origin,2),.99].astype(np.float32)[None]
    p.vision.detections=lambda frame: found.copy() if frame.shape[:2] != image.shape[:2] else np.zeros((0,5),np.float32)
    monkeypatch.setattr(p,'_flow_to',lambda *a:estimate)
    second=p.process(image,.85,.1)[0]
    assert second['id']==first['id'] and not second['predicted']
    assert p.roi_count==1
    assert len(p.runners[first['id']].frames)==2
    # Weak crop detection must not be passed into the tracker or classifier.
    found[0,4]=.2
    third=p.process(image,.85,.5)[0]
    assert third['predicted'] and not third['points']
    assert len(p.runners[first['id']].frames)==2


def test_last_seen_overlay_never_creates_pose(monkeypatch):
    monkeypatch.setattr(pipeline,'Vision',Trajectory)
    monkeypatch.setattr(pipeline,'FallClassifier',Scorer)
    monkeypatch.setattr(pipeline,'verify_weights',lambda:None)
    p=pipeline.Pipeline()
    image=np.zeros((480,640,3),np.uint8)
    first=p.process(image,.85,0)[0]
    p.vision.detections=lambda frame: np.zeros((0,5),np.float32)
    lost=p.process(image,.85,.2)[0]
    assert lost['predicted'] and lost['box_source']=='last_seen' and not lost['points']
    assert lost['label']!='NORMAL'
    assert len(p.runners[first['id']].frames)==1
    assert p.process(image,.85,.6)==[]
