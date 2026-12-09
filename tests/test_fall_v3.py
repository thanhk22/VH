"""Regression tests for V3; trajectories and probabilities are simulated."""
import numpy as np
from ai.t64.decision import CameraTest
from tests.test_motion_filter import example
from tests.test_event_integration import PoseSource

class ClipScorer:
    def __init__(self): self.calls=[]
    def probability(self, poses):
        self.calls.append(len(poses))
        return .96 if 6 <= len(poses) < 40 else .10


def test_event_window_recovers_diluted_score_without_lowering_threshold():
    for enabled in (False, True):
        vision, scorer = PoseSource(), ClipScorer()
        runner = CameraTest(vision, scorer, .85)
        runner.event_clip_enabled = enabled
        labels=[]
        for i in range(95):
            t=i/20
            vision.pose, box=example(np.clip((t-3.2)/.45,0,1))
            labels.append(runner.step(None,t,box)[0])
        assert ('FALL' in labels) == enabled


def test_local_clip_cannot_trigger_on_sleep_or_slow_descent():
    for duration in (4., 6.):
        vision, scorer = PoseSource(), ClipScorer()
        runner = CameraTest(vision, scorer, .85)
        for i in range(200):
            t=i/20
            vision.pose,box=example(np.clip((t-1)/duration,0,1))
            assert runner.step(None,t,box)[0] != 'FALL'
            assert runner.event_score is None
    vision, scorer = PoseSource(), ClipScorer()
    runner = CameraTest(vision, scorer, .85)
    for i in range(80):
        vision.pose, box=example(1)
        assert runner.step(None,i/20,box)[0] != 'FALL'
        assert runner.event_score is None


def test_lost_transition_not_normal_and_not_red():
    vision, scorer = PoseSource(), ClipScorer()
    scorer.probability = lambda poses: .01
    runner = CameraTest(vision, scorer, .85)
    for i in range(10):
        vision.pose,box=example(0)
        runner.step(None,i/20,box)
    runner.miss('lost', .5)
    for i in range(15,35):
        vision.pose,box=example(1)
        assert runner.step(None,i/20,box)[0] == 'THIEU DU LIEU'
    for i in range(35,60):
        vision.pose,box=example(0)
        label=runner.step(None,i/20,box)[0]
    assert label == 'NORMAL'
