"""Deterministic exercise of the actual web-worker adapter (no camera required)."""
import numpy as np
import pytest
from ai import pipeline
from tests.test_motion_filter import example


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
        assert np.shape(poses) == (64, 17, 3)
        return .86


def test_alert_requires_motion_and_score(monkeypatch):
    monkeypatch.setattr(pipeline, "Vision", Trajectory)
    monkeypatch.setattr(pipeline, "FallClassifier", Scorer)
    p = pipeline.Pipeline()
    image = np.zeros((480,640,3), np.uint8)
    def frame(i, threshold):
        return p.process(image, threshold, i/20)
    for i in range(63):
        assert frame(i, .85)[0]["confidence"] is None
    assert frame(63, .85)[0]["label"] == "CHUA XAC NHAN"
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
