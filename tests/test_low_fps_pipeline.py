"""Detector scheduling and identity checks with mocked model/flow outputs."""
import numpy as np
from ai import pipeline
from ai.t64.optical_tracker import FlowBox
from tests.test_t64_pipeline import Trajectory, Scorer
from tests.test_motion_filter import example


def create(monkeypatch):
    monkeypatch.setenv('VH_LOW_FPS','1')
    monkeypatch.setattr(pipeline,'Vision',Trajectory)
    monkeypatch.setattr(pipeline,'FallClassifier',Scorer)
    monkeypatch.setattr(pipeline,'verify_weights',lambda:None)
    p=pipeline.Pipeline()
    img=np.zeros((480,640,3),np.uint8)
    monkeypatch.setattr(p.flow,'seed',lambda *a:True)
    first=p.process(img,.85,0)[0]
    return p,img,first['id']


def test_pose_only_skips_one_detector_and_commits_after_same_id(monkeypatch):
    p,img,tid=create(monkeypatch)
    box=p.vision.box
    monkeypatch.setattr(p,'_flow_to',lambda *a:FlowBox(tuple(box),20))
    pose_only=p.process(img,.85,.6)[0]
    assert pose_only['predicted'] and pose_only['box_source']=='flow_pose'
    assert p.det_count==1 and p.pose_only_count==1
    assert len(p.runners[tid].frames)==1
    real=p.process(img,.85,1.2)[0]
    assert real['id']==tid and not real['predicted']
    assert p.det_count==2 and len(p.runners[tid].frames)==3


def test_provisional_not_committed_on_ambiguous_detection(monkeypatch):
    p,img,tid=create(monkeypatch)
    monkeypatch.setattr(p,'_flow_to',lambda *a:FlowBox(tuple(p.vision.box),20))
    p.process(img,.85,.6)
    p.vision.count=2
    p.process(img,.85,1.2)
    assert p.provisional is None
    assert len(p.runners[tid].frames) <= 2
    assert not p.pending_falls


def test_pose_replay_uses_capture_without_extra_detector(monkeypatch):
    p,img,tid=create(monkeypatch)
    p.vision.pose,p.vision.box=example(1)
    mid_pose,mid_box=example(.5)
    middle=np.ones_like(img)
    def flow(*a):
        p.flow_samples=[(.33,middle,FlowBox(tuple(mid_box),20))]
        return FlowBox(tuple(p.vision.box),20)
    monkeypatch.setattr(p,'_flow_to',flow)
    p.vision.keypoints=lambda frame,box:mid_pose if frame is middle else p.vision.pose
    real=p.process(img,.85,.667)[0]
    assert real['id']==tid and not real['predicted']
    assert p.det_count==2 and p.pose_replay_count==1
    assert len(p.runners[tid].frames)==3
    assert p.runners[tid].motion.anchor is not None


def test_full_low_cadence_confirmation_with_mid_capture(monkeypatch):
    p,img,tid=create(monkeypatch)
    mid=np.ones_like(img)
    mid_pose,mid_box=example(.5)
    def flow(frame,t,history):
        if abs(t-4)<.01:
            p.flow_samples=[(11/3,mid,FlowBox(tuple(mid_box),20))]
        return FlowBox(tuple(p.vision.box),20)
    monkeypatch.setattr(p,'_flow_to',flow)
    p.vision.keypoints=lambda frame,box:mid_pose if frame is mid else p.vision.pose
    labels=[]
    for i in range(1,10):
        t=i*2/3
        p.vision.pose,p.vision.box=example(0 if i<6 else 1)
        result=p.process(img,.85,t)
        labels.extend(x['label'] for x in result if not x['predicted'])
    assert 'FALL' in labels
    assert p.pose_replay_count>=1
    assert p.pose_only_count>=1
    assert len(p.runners)==1 and tid in p.runners
