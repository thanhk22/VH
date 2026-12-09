"""V4 synthetic low-cadence regressions (not measured clinical accuracy)."""
import numpy as np
from ai.t64.motion_filter import MotionFilter
from ai.t64.decision import CameraTest
from ai.t64.low_fps import usable_pose
from services.frame_buffer import FrameBuffer
from tests.test_motion_filter import example
from tests.test_event_integration import PoseSource, ScoreSource


def test_1_5_fps_v3_vs_v4_with_real_middle():
    times = [0, 2/3, 1., 4/3, 2., 8/3]
    progress = [0, 0, .5, 1, 1, 1]
    outcomes = []
    for sparse in (False, True):
        gate = MotionFilter(temporal_scores=True, sparse_mode=sparse)
        labels = [gate.update(t, *example(p), True) for t,p in zip(times,progress)]
        outcomes.append(any(labels))
    assert outcomes == [False, True]


def test_no_alarm_without_middle_even_at_high_score():
    gate = MotionFilter(temporal_scores=True, sparse_mode=True)
    assert not any(gate.update(i*2/3, *example(p), True) for i,p in enumerate([0,0,1,1,1,1]))


def test_v4_sleep_slow_lie_and_sitting():
    for fps in (1.5, 2.5, 5, 15):
        for duration, upright, already in [(4,False,False),(5,False,False),(.4,True,False),(4,False,True)]:
            gate = MotionFilter(temporal_scores=True, sparse_mode=True)
            for t in np.arange(0,8,1/fps):
                progress = 1 if already else np.clip((t-1)/duration,0,1)
                assert not gate.update(float(t), *example(progress,upright=upright), True)


def test_actual_gap_over_bound_cannot_confirm():
    gate = MotionFilter(temporal_scores=True, sparse_mode=True)
    for t,p in [(0,0),(.25,.5),(.5,1),(1.5,1),(2.2,1),(2.9,1)]:
        assert not gate.update(t,*example(p),True)


def test_high_score_missing_transition_not_normal():
    vision, scorer = PoseSource(), ScoreSource()
    gate = CameraTest(vision, scorer, .85, sparse_mode=True)
    for i,p in enumerate([0,0,0,0,1,1,1,1]):
        vision.pose, box = example(p)
        label,_,_ = gate.step(None,i*2/3,box)
        if p:
            assert label == 'THIEU DU LIEU'


def test_verification_timeout_without_model_support():
    vision, scorer = PoseSource(), ScoreSource()
    scorer.score = .1
    gate = CameraTest(vision, scorer, .85, sparse_mode=True)
    for i in range(50):
        t = i*.2
        vision.pose, box = example(np.clip((t-1)/.45,0,1))
        label,_,_ = gate.step(None,t,box)
        assert label != 'FALL'
    assert label == 'THIEU DU LIEU'


def test_roi_pose_validation_and_capture_fps():
    pose, box = example(0)
    assert usable_pose(pose,box)
    bad = pose.copy(); bad[5,2]=.1
    assert not usable_pose(bad,box)
    bad = pose.copy(); bad[11:13,0]+=500
    assert not usable_pose(bad,box)
    b=FrameBuffer()
    for i in range(10): b.append(i/10,np.zeros((8,8,3),np.uint8))
    assert b.fps(.9)==10
    assert b.fps(4)==0
