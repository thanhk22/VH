"""Synthetic regression tests, not evidence of real-world accuracy."""
import numpy as np
import pytest
from ai.t64.temporal_filter import TemporalFilter
from ai.t64.decision import CameraTest
from tests.test_motion_filter import example

class Vision:
    pose=None
    def keypoints(self,img,box): return self.pose
class Classifier:
    score=.1
    def probability(self,poses): return self.score

@pytest.mark.parametrize('fps',[1.5,2.5,5,15])
def test_fast_and_slow(fps):
    for duration,expected in ((.25,True),(4.,False)):
        f=TemporalFilter(); outcomes=[]
        for t in np.arange(0,10,1/fps):
            p=float(np.clip((t-2)/duration,0,1))
            outcomes.append(f.update(t,*example(p),.99 if p>.9 else .1,.85))
        assert any(outcomes)==expected

def test_one_side_and_late_score():
    f=TemporalFilter()
    for i,p in enumerate([0,0,0,1,1,1,1,1,1,1,1,1]):
        pose,box=example(p); pose[[6,12],2]=.1
        score=.99 if i>=9 else .1
        got=f.update(i/1.5,pose,box,score,.85)
        assert got==(i>=10)

def test_sleep_sitting_and_single_spike():
    for seq,up in [([1]*25,False),([0,0,0,1,1,1,1],True),([0,0,0,1,0,0,0],False)]:
        f=TemporalFilter()
        assert not any(f.update(i/1.5,*example(p,upright=up),.99,.85) for i,p in enumerate(seq))

def test_gap_before_transition_not_alarm():
    f=TemporalFilter()
    for i in range(3): f.update(i*.5,*example(0),.1,.85)
    f.miss(1.3)
    assert not any(f.update(1.5+i*.5,*example(1),.99,.85) for i in range(10))
    assert f.status=='THIEU DU LIEU'

def test_short_miss_after_witnessed_transition():
    f=TemporalFilter()
    for i,p in enumerate([0,0,0,1]): f.update(i*.5,*example(p),.99,.85)
    assert f.candidate
    f.miss(1.7)
    assert not f.update(2.,*example(1),.99,.85)
    assert f.update(2.5,*example(1),.99,.85)

def test_timeout_does_not_confirm_from_late_score():
    f=TemporalFilter()
    for i in range(30):
        assert not f.update(i*.5,*example(0 if i<3 else 1),.1 if i<22 else .99,.85)
    assert f.status=='THIEU DU LIEU'

def test_latch_recovery_and_no_score():
    f=TemporalFilter()
    for i,p in enumerate([0,0,0,1,1]): f.update(i*.5,*example(p),.99,.85)
    assert f.confirmed
    assert f.update(2.5,*example(1),None,.85)
    f.miss(2.7)
    assert f.update(3.,*example(1),.1,.85)
    assert f.update(3.5,*example(0),.1,.85)
    assert not f.update(4.,*example(0),.1,.85)
    assert f.recovered

@pytest.mark.parametrize('mode',['legacy','review','trial'])
def test_adapter_modes(monkeypatch,mode):
    monkeypatch.setenv('VH_FALL_FILTER',mode)
    monkeypatch.setenv('VH_ENDPOINT_RECOVERY','off')
    v,c=Vision(),Classifier(); g=CameraTest(v,c,.85,sparse_mode=True)
    labels=[]
    for i,p in enumerate([0,0,0,0,0,1,1,1,1]):
        v.pose,b=example(p); c.score=.99 if p else .1
        labels.append(g.step(None,i/1.5,b)[0])
    assert ('FALL' in labels)==(mode=='trial'),labels
    if mode=='trial':
        c.score=.01
        assert g.step(None,6.,b)[0]=='FALL'
        assert g.miss('lost',6.2)[0]=='FALL'

def test_adapter_replay_cannot_confirm(monkeypatch):
    monkeypatch.setenv('VH_FALL_FILTER','trial')
    v,c=Vision(),Classifier(); g=CameraTest(v,c,.85,sparse_mode=True)
    for i in range(5):
        v.pose,b=example(0); g.step(None,i*.5,b)
    v.pose,b=example(1); c.score=.99
    assert g.step(None,2.5,b)[0]!='FALL'
    assert g.step(None,3.,b,classify=False)[0]!='FALL'
    assert g.step(None,3.5,b)[0]=='FALL'

def test_adapter_unusable_pose_does_not_fake_buffer(monkeypatch):
    monkeypatch.setenv('VH_FALL_FILTER','trial')
    v,c=Vision(),Classifier(); g=CameraTest(v,c,.85,sparse_mode=True)
    v.pose,b=example(0); v.pose[:,2]=.05
    assert g.step(None,0,b)[0].startswith('Khung xuong')
    assert len(g.frames)==0
