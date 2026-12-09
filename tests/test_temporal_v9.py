"""Synthetic regression cases for AI-first trial; not accuracy validation."""
import numpy as np
import pytest
from ai.t64.temporal_v9 import TemporalV9
from ai.t64.decision import CameraTest
from tests.test_motion_filter import example
from tests.test_temporal_filter import Vision, Classifier

TH=.8

def seed(f):
    for t in (0.,.5,1.): assert not f.update(t,*example(0),.1,TH)

def test_high_not_normal_without_history():
    f=TemporalV9()
    for t in np.arange(0,5,.4):
        assert not f.update(t,*example(1),.89,TH)
        assert f.status=='CHUA XAC NHAN'

def test_no_descent_or_box_shrink_required():
    f=TemporalV9(); seed(f)
    p,b=example(1); p=p.copy(); p[:,1]-=96
    _,b=example(0) # same box; no hip lowering
    assert not f.update(1.5,p,b,.89,TH)
    assert f.status=='CHUA XAC NHAN'
    assert f.update(1.9,p,b,.89,TH)

def test_weak_pose_keeps_evidence():
    f=TemporalV9(); seed(f)
    assert not f.update(1.5,*example(1),.89,TH)
    f.miss(1.7,pose_gap=True)
    assert len(f.high)==1
    assert f.update(2.1,*example(1),.91,TH)

def test_no_score_replay_or_duplicate():
    f=TemporalV9(); seed(f)
    assert not f.update(1.5,*example(1),.89,TH)
    assert not f.update(1.5,*example(1),.89,TH)
    assert not f.update(1.9,*example(1),None,TH)
    assert len(f.high)==1
    assert f.update(2.3,*example(1),.89,TH)

def test_relink_requires_verification_and_fresh_scores():
    for verified in (True,False):
        f=TemporalV9(); seed(f); f.update(1.5,*example(1),.89,TH)
        f.miss(1.7); f.relink(verified)
        assert not f.update(2.,*example(1),.89,TH)
        assert f.update(2.4,*example(1),.89,TH)==verified

def test_verified_gap_before_fall():
    f=TemporalV9(); seed(f); f.miss(1.2,pose_gap=True)
    assert not f.update(1.9,*example(1),.89,TH)
    assert f.update(2.3,*example(1),.89,TH)

def test_expiry_no_late_fall():
    f=TemporalV9(); seed(f); f.update(1.5,*example(1),.89,TH)
    f.miss(4.2,pose_gap=True)
    assert not any(f.update(t,*example(1),.99,TH) for t in (4.5,5.,6.))

def test_latched_until_observed_recovery():
    f=TemporalV9(); seed(f); f.update(1.5,*example(1),.89,TH)
    assert f.update(1.9,*example(1),.89,TH)
    f.miss(2.,pose_gap=True)
    assert f.update(2.3,*example(1),.1,TH)
    assert f.update(2.6,*example(0),.1,TH)
    assert not f.update(3.1,*example(0),.1,TH) and f.recovered

@pytest.mark.parametrize('fps',[1.5,2.5,6.2,15])
def test_fast_slow_sleep_sit(fps):
    for duration,expected in ((.25,True),(4.,False)):
        f=TemporalV9(); values=[]
        for t in np.arange(0,10,1/fps):
            p=float(np.clip((t-2)/duration,0,1))
            values.append(f.update(t,*example(p),.99 if p>.9 else .1,TH))
        assert any(values)==expected
    f=TemporalV9()
    assert not any(f.update(t,*example(1),.99,TH) for t in np.arange(0,6,1/fps))
    f=TemporalV9()
    assert not any(f.update(t,*example(float(np.clip((t-2)/.25,0,1)),upright=True),.1 if t<2 else .99,TH) for t in np.arange(0,6,1/fps))

def setup_adapter(monkeypatch):
    monkeypatch.setenv('VH_FILTER_V9','1'); monkeypatch.setenv('VH_FALL_FILTER','trial')
    monkeypatch.setenv('VH_FILTER_V8','1'); monkeypatch.setenv('VH_ENDPOINT_RECOVERY','off')
    v,c=Vision(),Classifier(); g=CameraTest(v,c,TH,sparse_mode=True)
    for t in (0,.25,.5,.75,1,1.25,1.5):
        v.pose,b=example(0); g.step(None,t,b)
    return v,c,g

def test_adapter_no_legacy_veto(monkeypatch):
    v,c,g=setup_adapter(monkeypatch)
    assert g.v9 and not g.v8
    v.pose,b=example(1); v.pose[:,1]-=96; _,b=example(0); c.score=.89
    assert g.step(None,1.9,b)[0]=='CHUA XAC NHAN'
    assert g.step(None,2.3,b)[0]=='FALL'

def test_adapter_high_no_history_not_normal(monkeypatch):
    v,c,g=setup_adapter(monkeypatch); g.clear(); c.score=.89
    for t in (2.,2.25,2.5,2.75,3.):
        v.pose,b=example(1); label,score,_=g.step(None,t,b)
    assert score==.89 and label=='CHUA XAC NHAN'

def test_adapter_weak_pose_and_recovery(monkeypatch):
    v,c,g=setup_adapter(monkeypatch); c.score=.89
    v.pose,b=example(1)
    assert g.step(None,1.9,b,matched_hint=True)[0]=='CHUA XAC NHAN'
    v.pose[:,2]=.05
    assert g.step(None,2.1,b,matched_hint=True)[0]!='FALL'
    v.pose,b=example(1)
    assert g.step(None,2.3,b,matched_hint=True)[0]=='FALL'

def test_adapter_threshold_changes(monkeypatch):
    v,c,g=setup_adapter(monkeypatch); g.threshold=.9; c.score=.1
    for t in (1.75,2.,2.25): v.pose,b=example(0); g.step(None,t,b)
    v.pose,b=example(1); c.score=.89
    assert all(g.step(None,t,b,matched_hint=True)[0]!='FALL' for t in (2.6,3.,3.4))

def test_adapter_unverified_far_box_drops_history(monkeypatch):
    v,c,g=setup_adapter(monkeypatch); c.score=.89
    v.pose,b=example(1); g.step(None,1.9,b,matched_hint=True)
    g.miss('Mất dấu',2.0)
    v.pose[:,0]+=1000; b=b+np.array([1000,0,1000,0])
    assert all(g.step(None,t,b)[0]!='FALL' for t in (2.2,2.5,2.8,3.1,3.4,3.7))


def test_adapter_retains_baseline_across_verified_gap(monkeypatch):
    v,c,g=setup_adapter(monkeypatch); c.score=.89; v.pose,b=example(1)
    assert g.step(None,2.8,b,matched_hint=True)[0]!='FALL'
    assert g.temporal.candidate
    for t in (3.0,3.2,3.4,3.6):
        assert g.step(None,t,b,matched_hint=True)[0]!='FALL'
    assert g.step(None,4.0,b,matched_hint=True)[0]=='FALL'


def test_slow_transition_even_with_high_middle_scores():
    for fps in (1.5,2.5,6.2,15):
        f=TemporalV9()
        assert not any([f.update(t,*example(float(np.clip((t-2)/4,0,1))),.1 if t<2 else .99,TH)
                        for t in np.arange(0,10,1/fps)])
