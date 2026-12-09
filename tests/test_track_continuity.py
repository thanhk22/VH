"""Regression for real 1.94-2.04s timestamp gaps. No real camera/model."""
import numpy as np
import pytest
from ai.t64.decision import CameraTest
from services.runtime import capture_reset_reason
from tests.test_motion_filter import example
from tests.test_temporal_filter import Vision, Classifier


def setup(monkeypatch, enabled=True):
    monkeypatch.setenv('VH_FILTER_V9','1')
    monkeypatch.setenv('VH_FALL_FILTER','trial')
    monkeypatch.setenv('VH_TRACK_CONTINUITY',str(int(enabled)))
    v,c=Vision(),Classifier()
    return v,c,CameraTest(v,c,.8,sparse_mode=True)


@pytest.mark.parametrize('gap',[1.94,2.04,2.5])
def test_capture_gap_no_pipeline_reset(gap):
    assert capture_reset_reason(1,1,0,gap,True) is None


def test_reset_camera_switch_large_gap_and_clock():
    assert capture_reset_reason(1,2,0,.1,True)=='camera_epoch'
    assert capture_reset_reason(1,1,0,3.01,True)=='capture_gap'
    assert capture_reset_reason(1,1,1,1,True)=='nonmonotonic_timestamp'
    assert capture_reset_reason(1,1,0,2.04,False)=='capture_gap'


@pytest.mark.parametrize('gap',[1.94,2.04,2.5])
def test_unique_real_stable_detection_gets_five_samples(monkeypatch,gap):
    v,c,g=setup(monkeypatch)
    v.pose,b=example(0)
    for i in range(5):
        label,score,_=g.step(None,i*gap,b,continuity_verified=True)
        assert len(g.frames)==i+1
    assert score==.1
    assert label!='FALL'
    assert len(set(g.times))==5


@pytest.mark.parametrize('enabled,verified,gap',[(False,True,1.94),(True,False,1.94),(True,True,2.51)])
def test_no_unverified_or_unbounded_bridge(monkeypatch,enabled,verified,gap):
    v,c,g=setup(monkeypatch,enabled)
    v.pose,b=example(0)
    g.step(None,0,b)
    g.step(None,gap,b,continuity_verified=verified)
    assert len(g.frames)==1


def test_far_box_never_bridged(monkeypatch):
    v,c,g=setup(monkeypatch)
    v.pose,b=example(0)
    g.step(None,0,b)
    g.step(None,1.94,b+np.array([900,0,900,0]),continuity_verified=True)
    assert len(g.frames)==1


def test_no_fabricated_pose_or_replay_bridge(monkeypatch):
    v,c,g=setup(monkeypatch)
    v.pose,b=example(0)
    g.step(None,0,b)
    g.step(None,1.94,b,pose_override=v.pose,continuity_verified=True,classify=False)
    assert len(g.frames)==1


def test_high_score_already_lying_no_false_confirmation(monkeypatch):
    v,c,g=setup(monkeypatch); c.score=.99
    v.pose,b=example(1)
    for i in range(12):
        label,score,_=g.step(None,2*i,b,continuity_verified=True)
        assert label!='FALL'
    assert score==.99 and len(g.frames)==6
    assert g.times[-1]-g.times[0]<=10


def test_pipeline_stable_track_log_pattern(monkeypatch):
    from ai import pipeline
    from tests.test_t64_pipeline import Trajectory, Scorer
    monkeypatch.setenv('VH_FILTER_V9','1')
    monkeypatch.setenv('VH_FALL_FILTER','trial')
    monkeypatch.setenv('VH_TRACK_CONTINUITY','1')
    monkeypatch.setenv('VH_LOW_FPS','1')
    monkeypatch.setenv('VH_FAST_POSE','0')
    monkeypatch.setattr(pipeline,'Vision',Trajectory)
    monkeypatch.setattr(pipeline,'FallClassifier',Scorer)
    monkeypatch.setattr(pipeline,'verify_weights',lambda:None)
    p=pipeline.Pipeline()
    img=np.zeros((480,640,3),np.uint8)
    ids=[]
    for t in (0,1.94,3.98,5.92,7.96):
        rows=p.process(img,.8,t)
        assert len(rows)==1
        ids.append(rows[0]['id'])
    assert len(set(ids))==1
    assert len(p.runners[ids[0]].frames)==5
    assert p.classifier.calls==1
    assert rows[0]['model_probability']==.86
    assert rows[0]['label']!='FALL'
