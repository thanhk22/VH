import numpy as np
from ai.t64.endpoint_recovery import EndpointRecovery
from ai.t64.decision import CameraTest
from tests.test_motion_filter import example
from tests.test_event_integration import PoseSource, ScoreSource


def evaluate(progress, *, score=.99, fps=1.5):
    gate=EndpointRecovery()
    return [gate.update(i/fps,*example(p),score,.85) for i,p in enumerate(progress)]


def test_endpoint_only_fast_drop():
    assert evaluate([0,0,0,1,1,1]) == [False,False,False,False,True,True]


def test_endpoint_sleep_slow_lie_and_spike():
    assert not any(evaluate([1]*12))
    for fps in (1.5,2.5,5,15):
        assert not any(evaluate([np.clip((i/fps-1)/4,0,1) for i in range(int(8*fps))],fps=fps))
    assert not any(evaluate([1,1,0,1,1,1]))
    assert not any(evaluate([0,0,0,1,0,0]))
    assert not any(evaluate([0,0,0,1,1,1],score=.3))


def test_weak_pose_or_missing_frame_clears_candidate():
    gate=EndpointRecovery()
    for i,p in enumerate([0,0,0,1]):
        assert not gate.update(i/1.5,*example(p),.99,.85)
    gate.clear()
    assert not gate.update(4/1.5,*example(1),.99,.85)
    assert not gate.update(5/1.5,*example(1),.99,.85)
    gate=EndpointRecovery()
    for i,p in enumerate([0,0,0]):
        gate.update(i/1.5,*example(p),.99,.85)
    pose,box=example(1); pose[5,2]=.1
    assert not gate.update(2.,pose,box,.99,.85)
    assert not gate.update(2.667,*example(1),.99,.85)


def test_upright_quick_sitting():
    gate=EndpointRecovery()
    for i,p in enumerate([0,0,0,1,1,1]):
        assert not gate.update(i/1.5,*example(p,upright=True),.99,.85)


def test_decision_review_vs_trial(monkeypatch):
    for mode in ('off','review','trial'):
        monkeypatch.setenv('VH_ENDPOINT_RECOVERY',mode)
        vision, scorer=PoseSource(),ScoreSource()
        gate=CameraTest(vision,scorer,.85,sparse_mode=True)
        labels=[]
        for i,p in enumerate([0,0,0,0,0,1,1,1,1]):
            vision.pose, box=example(p)
            labels.append(gate.step(None,i/1.5,box)[0])
        assert ('FALL' in labels)==(mode=='trial'), (mode,labels)
        if mode=='review': assert 'NGHI NGO NGA - KIEM TRA' in labels
        if mode=='off': assert labels[-1]=='THIEU DU LIEU'
        if mode=='trial':
            scorer.score=.01
            assert gate.step(None,6.,box)[0]=='FALL'


def test_trial_does_not_bypass_missing_track(monkeypatch):
    monkeypatch.setenv('VH_ENDPOINT_RECOVERY','trial')
    vision,scorer=PoseSource(),ScoreSource()
    gate=CameraTest(vision,scorer,.85,sparse_mode=True)
    for i in range(5):
        vision.pose,box=example(0); gate.step(None,i/1.5,box)
    gate.miss('lost',3.)
    for i in range(5,11):
        vision.pose,box=example(1)
        assert gate.step(None,i/1.5,box)[0]!='FALL'
