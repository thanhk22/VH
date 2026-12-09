import numpy as np
import pytest
from ai.t64.temporal_v8 import TemporalV8
from ai.t64.decision import CameraTest
from tests.test_motion_filter import example
from tests.test_temporal_filter import Vision, Classifier


def seed(f, score=.99):
    for t in (0.,.5,1.): assert not f.update(t,*example(0),.1,.85)
    assert not f.update(1.5,*example(1),score,.85)
    assert f.candidate


def test_interleaved_weak_pose_no_reset():
    f=TemporalV8(); seed(f)
    assert not f.update(1.8,*example(.54),.99,.85)
    assert len(f.high)==1
    assert f.update(2.2,*example(1),.99,.85)


def test_verified_missing_pose_preserves_scores():
    f=TemporalV8(); seed(f); f.miss(1.8,pose_gap=True)
    assert len(f.high)==1
    assert f.update(2.2,*example(1),.99,.85)


def test_hard_loss_requires_fresh_scores():
    f=TemporalV8(); seed(f); f.miss(1.8)
    assert not f.high
    assert not f.update(2.2,*example(1),.99,.85)
    assert f.update(2.6,*example(1),.99,.85)


def test_loss_before_transition_no_false_red():
    f=TemporalV8(True)
    for t in (0.,.5,1.): f.update(t,*example(0),.1,.85)
    f.miss(1.2)
    assert not any(f.update(t,*example(1),.99,.85) for t in np.arange(1.5,6,.4))
    assert f.status=='THIEU DU LIEU'


def test_expiry_and_duplicates():
    f=TemporalV8(); seed(f)
    assert not f.update(1.5,*example(1),.99,.85)
    assert len(f.high)==1
    f.miss(4.1,pose_gap=True)
    assert not f.candidate
    assert not f.update(4.5,*example(1),.99,.85)


def test_geometry_low_classifier_opt_in():
    for flag in (False,True):
        f=TemporalV8(flag); seed(f,.1)
        assert not f.update(1.9,*example(1),.1,.85)
        assert f.update(2.3,*example(1),.1,.85)==flag
        assert f.status==('FALL' if flag else 'CHUA XAC NHAN')


def test_geometry_not_from_roi():
    f=TemporalV8(True)
    for t in (0,.5,1): f.update(t,*example(0),.1,.85)
    f.update(1.5,*example(1),.1,.85,detector=False)
    assert not any(f.update(t,*example(1),.1,.85) for t in (1.9,2.3,2.7))


def test_geometry_replay_cannot_confirm():
    f=TemporalV8(True); seed(f,.1)
    assert not any(f.update(t,*example(1),None,.85) for t in (1.9,2.3,2.7))


@pytest.mark.parametrize('fps',[1.5,2.5,6.2,15])
def test_controls_and_fast(fps):
    for duration,expected in ((.25,True),(4.,False)):
        f=TemporalV8(True)
        assert any([f.update(t,*example(float(np.clip((t-2)/duration,0,1))),.99,.85) for t in np.arange(0,10,1/fps)])==expected
    for progress,up in ((1,False),(0,True)):
        f=TemporalV8(True)
        assert not any(f.update(t,*example(progress,upright=up),.99,.85) for t in np.arange(0,10,1/fps))
    f=TemporalV8(True)
    assert not any(f.update(t,*example(float(np.clip((t-2)/.25,0,1)),upright=True),.99,.85) for t in np.arange(0,10,1/fps))


def test_adapter_weak_pose_and_latch(monkeypatch):
    monkeypatch.setenv('VH_FILTER_V8','1'); monkeypatch.setenv('VH_FALL_FILTER','trial'); monkeypatch.setenv('VH_V8_GEOMETRY','0')
    v,c=Vision(),Classifier(); g=CameraTest(v,c,.85,sparse_mode=True)
    for t in (0,.25,.5,.75,1): v.pose,b=example(0); g.step(None,t,b)
    c.score=.99; v.pose,b=example(1)
    assert g.step(None,1.5,b,matched_hint=True)[0]!='FALL'
    v.pose=v.pose.copy(); v.pose[:,2]=.05
    assert g.step(None,1.8,b,matched_hint=True)[0]!='FALL'
    v.pose,b=example(1)
    assert g.step(None,2.2,b,matched_hint=True)[0]=='FALL'
    assert g.miss('lost',2.5)[0]=='FALL'


def test_adapter_low_score_geometry(monkeypatch):
    monkeypatch.setenv('VH_FILTER_V8','1'); monkeypatch.setenv('VH_FALL_FILTER','trial'); monkeypatch.setenv('VH_V8_GEOMETRY','1')
    v,c=Vision(),Classifier(); g=CameraTest(v,c,.85,sparse_mode=True)
    for t in (0,.25,.5,.75,1): v.pose,b=example(0); g.step(None,t,b)
    v.pose,b=example(1)
    assert g.step(None,1.5,b,matched_hint=True)[0]=='CHUA XAC NHAN'
    assert g.step(None,1.9,b,matched_hint=True)[0]=='CHUA XAC NHAN'
    assert g.step(None,2.3,b,matched_hint=True)[0]=='FALL'
    assert g.last_score==.1 and g.alert_score is None
