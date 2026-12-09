"""Scheduler regressions with mocked vision/classifier; no live FPS claim."""
import numpy as np
import pytest
from ai import pipeline
from ai.t64.fast_pose import valid_roi_pose
from ai.t64.optical_tracker import FlowBox
from tests.test_t64_pipeline import Trajectory, Scorer
from tests.test_motion_filter import example


def create(monkeypatch):
    monkeypatch.setenv('VH_LOW_FPS','1')
    monkeypatch.setenv('VH_FAST_POSE','1')
    monkeypatch.setenv('VH_FALL_FILTER','trial')
    monkeypatch.setenv('VH_ENDPOINT_RECOVERY','off')
    monkeypatch.setattr(pipeline,'Vision',Trajectory)
    monkeypatch.setattr(pipeline,'FallClassifier',Scorer)
    monkeypatch.setattr(pipeline,'verify_weights',lambda:None)
    p=pipeline.Pipeline()
    img=np.zeros((480,640,3),np.uint8)
    monkeypatch.setattr(p.flow,'seed',lambda *a:True)
    first=p.process(img,.85,0)[0]
    monkeypatch.setattr(p,'_flow_to',lambda *a:FlowBox(tuple(p.vision.box),20))
    return p,img,first['id']


def test_fast_burst_and_same_id_commit(monkeypatch):
    p,img,tid=create(monkeypatch)
    for t in (.1,.2,.3,.4):
        row=p.process(img,.85,t)[0]
        assert row['predicted'] and row['label']!='FALL'
    assert p.det_count==1 and len(p.runners[tid].frames)==1
    row=p.process(img,.85,.5)[0]
    assert not row['predicted'] and row['id']==tid
    assert p.det_count==2 and p.fast_committed==4 and len(p.runners[tid].frames)==6
    assert not p.fast_pending


def test_fast_ambiguous_discards(monkeypatch):
    p,img,tid=create(monkeypatch)
    for t in (.1,.2): p.process(img,.85,t)
    p.vision.count=2
    p.process(img,.85,.9)
    assert not p.fast_pending and p.fast_committed==0
    assert p.fast_discarded==2 and len(p.runners[tid].frames)<=2


def test_fast_flow_failure_discards(monkeypatch):
    p,img,tid=create(monkeypatch)
    p.process(img,.85,.1)
    monkeypatch.setattr(p,'_flow_to',lambda *a:None)
    p.process(img,.85,.3)
    assert p.fast_committed==0 and p.fast_discarded==1
    assert p.det_count==2


def test_fast_detector_deadline(monkeypatch):
    p,img,tid=create(monkeypatch)
    p.process(img,.85,.4)
    p.process(img,.85,.86)
    assert p.det_count==2 and p.fast_committed==1


def test_one_side_roi_but_not_weak_pose():
    pose,box=example(0)
    pose[[6,12],2]=.1
    assert valid_roi_pose(.1,pose,box)
    pose[:,2]=.1
    assert not valid_roi_pose(.2,pose,box)


def test_fast_fall_only_after_detector(monkeypatch):
    p,img,tid=create(monkeypatch)
    labels=[]
    for i in range(1,31):
        t=i*.1
        p.vision.pose,p.vision.box=example(0 if t<1.3 else 1)
        # Synthetic flow follows the same person; real detector must validate.
        for row in p.process(img,.85,t):
            if not row['predicted']:
                labels.append(row['label'])
        if 'FALL' in labels: break
    assert 'FALL' in labels and p.fast_committed>0
    assert p.det_count < p.det_count+p.pose_only_count


def test_fast_already_lying_no_alarm(monkeypatch):
    p,img,tid=create(monkeypatch)
    p.reset()
    p.vision.pose,p.vision.box=example(1)
    for i in range(30):
        rows=p.process(img,.85,i*.1)
        assert not any(r['label']=='FALL' for r in rows)


def test_fast_real_flow_on_textured_capture(monkeypatch):
    # Real OpenCV LK on a synthetic stationary textured image; inference mocked.
    monkeypatch.setenv('VH_LOW_FPS','1')
    monkeypatch.setenv('VH_FAST_POSE','1')
    monkeypatch.setenv('VH_FALL_FILTER','trial')
    monkeypatch.setattr(pipeline,'Vision',Trajectory)
    monkeypatch.setattr(pipeline,'FallClassifier',Scorer)
    monkeypatch.setattr(pipeline,'verify_weights',lambda:None)
    p=pipeline.Pipeline()
    img=np.random.default_rng(12).integers(0,256,(480,640,3),dtype=np.uint8)
    tid=p.process(img,.0+ .85,0)[0]['id']
    assert p.flow_id==tid
    history=[]
    for i in range(1,6):
        t=i*.1
        history.append((t,img))
        p.process(img,.85,t,history=history)
    assert p.fast_committed==4 and p.det_count==2


def test_fast_early_event_clip(monkeypatch):
    from ai.t64.decision import CameraTest
    monkeypatch.setenv('VH_FAST_POSE','1')
    monkeypatch.setenv('VH_FALL_FILTER','trial')
    monkeypatch.setenv('VH_EVENT_CLIP','1')
    class ClipScore:
        def __init__(self): self.lengths=[]
        def probability(self, poses):
            self.lengths.append(len(poses))
            return .99 if 5<=len(poses)<=10 else .1
    scorer=ClipScore()
    r=CameraTest(None,scorer,.85,sparse_mode=True)
    for i in range(25):
        pose,b=example(0)
        r.step(None,i*.15,b,matched_hint=True,pose_override=pose)
    labels=[]
    for i in range(25,35):
        pose,b=example(1)
        labels.append(r.step(None,i*.15,b,matched_hint=True,pose_override=pose)[0])
    assert 'FALL' in labels
    assert 5 in scorer.lengths


def test_fast_slow_lie_no_alarm(monkeypatch):
    p,img,tid=create(monkeypatch)
    for i in range(1,81):
        t=i*.1
        p.vision.pose,p.vision.box=example(float(np.clip((t-2)/4,0,1)))
        assert not any(r['label']=='FALL' for r in p.process(img,.85,t))
