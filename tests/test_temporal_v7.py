"""Synthetic regressions for the opt-in V7 filter and fast scheduler."""
import numpy as np
import pytest
from ai.t64.temporal_v7 import TemporalV7
from ai.t64.decision import CameraTest
from tests.test_motion_filter import example
from tests.test_temporal_filter import Vision, Classifier


def seed(f):
    for t in (0., .5, 1.):
        assert not f.update(t, *example(0), .1, .85)
    assert not f.update(1.5, *example(1), .99, .85)
    assert f.candidate


def test_witnessed_drop_survives_weak_posture_then_fresh_scores():
    f=TemporalV7(); seed(f)
    # A valid skeleton with intermediate tilt is not a fresh down observation.
    assert not f.update(1.8,*example(.54),.99,.85)
    assert f.candidate and f.down_count==0 and not f.high
    assert not f.update(2.2,*example(1),.99,.85)
    assert f.update(2.6,*example(1),.99,.85)


def test_relaxed_posture_only_after_witnessed_drop():
    f=TemporalV7(); seed(f)
    p,b=example(.58)
    # Retain descent/low posture, but no longer require full initial geometry.
    assert f.update(2.,p,b,.99,.85)
    g=TemporalV7()
    assert not any(g.update(t,p,b,.99,.85) for t in np.arange(0,5,.3))


def test_short_missing_pose_preserves_event_but_not_score():
    f=TemporalV7(); seed(f)
    f.miss(2.)
    assert f.candidate and not f.high
    assert not f.update(2.8,*example(1),.99,.85)
    assert f.update(3.2,*example(1),.99,.85)


def test_long_gap_and_missing_transition_still_rejected():
    f=TemporalV7(); seed(f); f.miss(3.2)
    assert not f.candidate
    assert not any(f.update(t,*example(1),.99,.85) for t in np.arange(3.5,8,.5))
    f=TemporalV7()
    for t in (0,.5,1): f.update(t,*example(0),.1,.85)
    f.miss(1.2)
    assert not any(f.update(t,*example(1),.99,.85) for t in np.arange(1.5,7,.5))


def test_recovery_cancels_unconfirmed_candidate():
    f=TemporalV7(); seed(f)
    assert not f.update(2.,*example(0),.99,.85)
    assert not f.candidate
    assert not f.update(2.5,*example(1),.99,.85)


def test_no_duplicate_scores_and_no_expired_event():
    f=TemporalV7(); seed(f)
    assert not f.update(1.5,*example(1),.99,.85)
    assert len(f.high)==1
    f=TemporalV7(); seed(f)
    for t in np.arange(2.,10.,.5): assert not f.update(t,*example(1),.1,.85)
    for t in np.arange(10.,14.,.5): assert not f.update(t,*example(1),.99,.85)


@pytest.mark.parametrize('fps',[1.5,2.5,6.2,15.])
def test_fast_and_slow_at_realistic_sampling(fps):
    for duration, expected in ((.25,True),(4.,False)):
        f=TemporalV7(); out=[]
        for t in np.arange(0,10,1/fps):
            p=float(np.clip((t-2)/duration,0,1))
            out.append(f.update(t,*example(p),.99 if p>.9 else .1,.85))
        assert any(out)==expected


def test_adapter_keeps_event_after_same_id_gap(monkeypatch):
    monkeypatch.setenv('VH_FILTER_V7','1'); monkeypatch.setenv('VH_FALL_FILTER','trial')
    v,c=Vision(),Classifier(); g=CameraTest(v,c,.85,sparse_mode=True)
    for t in (0,.25,.5,.75,1):
        v.pose,b=example(0); g.step(None,t,b)
    v.pose,b=example(1); c.score=.99
    assert g.step(None,1.5,b,matched_hint=True)[0]!='FALL'
    g.miss('weak pose',2.)
    assert g.step(None,2.8,b,matched_hint=True)[0]!='FALL'
    assert g.temporal.candidate
    assert g.step(None,3.,b,matched_hint=True)[0]!='FALL'
    for t in (3.2,3.4,3.6): g.step(None,t,b,matched_hint=True)
    assert g.step(None,3.9,b,matched_hint=True)[0]=='FALL'


def test_adapter_does_not_transfer_across_distant_box(monkeypatch):
    monkeypatch.setenv('VH_FILTER_V7','1'); monkeypatch.setenv('VH_FALL_FILTER','trial')
    v,c=Vision(),Classifier(); g=CameraTest(v,c,.85,sparse_mode=True)
    for t in (0,.25,.5,.75,1):
        v.pose,b=example(0); g.step(None,t,b)
    v.pose,b=example(1); c.score=.99; g.step(None,1.5,b,matched_hint=True)
    assert g.temporal.candidate
    v.pose=v.pose.copy(); v.pose[:,:2]+=1000; b=b+1000
    assert g.step(None,2.8,b)[0]!='FALL'
    assert not g.temporal.candidate


def test_urgent_detector_after_provisional_descent(monkeypatch):
    from tests.test_fast_pose import create
    monkeypatch.setenv('VH_FILTER_V7','1')
    p,img,tid=create(monkeypatch)
    # Warm up same-ID baseline using detector-verified batches.
    for t in np.arange(.1,1.1,.1): p.process(img,.85,float(t))
    assert p.runners[tid].temporal.baseline is not None
    p.vision.pose,p.vision.box=example(1)
    old=p.det_count
    row=p.process(img,.85,1.1)[0]
    assert row['predicted'] and p.fast_urgent and p.det_count==old
    p.process(img,.85,1.2)
    assert p.det_count==old+1 and not p.fast_urgent


def test_weak_pose_during_same_track_bridge():
    f=TemporalV7()
    for t in (0,.3,.6): f.update(t,*example(0),.1,.85)
    f.miss(.8,pose_gap=True)
    assert not f.update(1.1,*example(1),.99,.85)
    assert f.candidate
    assert f.update(1.5,*example(1),.99,.85)


def test_weak_pose_bridge_expires_or_real_loss_cancels():
    for hard_loss in (False, True):
        f=TemporalV7()
        for t in (0,.3,.6): f.update(t,*example(0),.1,.85)
        f.miss(.8,pose_gap=True)
        if hard_loss: f.miss(.9)
        start=1.1 if hard_loss else 1.7
        assert not any(f.update(t,*example(1),.99,.85) for t in np.arange(start,5,.4))


def test_verified_batch_fall_survives_current_weak_pose(monkeypatch):
    from tests.test_fast_pose import create
    monkeypatch.setenv('VH_FILTER_V7','1')
    p,img,tid=create(monkeypatch)
    for t in np.arange(.1,1.1,.1): p.process(img,.85,float(t))
    p.vision.pose,p.vision.box=example(1)
    p.process(img,.85,1.1)
    p.process(img,.85,1.2)
    for t in (1.4,1.6,1.8): p.process(img,.85,t)
    # Same identity detector refresh, but current pose is obscured. The
    # already verified batch contains a real earlier confirmation.
    p.vision.pose=p.vision.pose.copy(); p.vision.pose[:,2]=.05
    p.process(img,.85,2.1)
    assert any(e['id']==tid and e['label']=='FALL' and not e['predicted'] for e in p.pending_falls)
