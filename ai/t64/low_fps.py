"""Bounded pose-only crops. Flow gives a location, never a synthetic skeleton.
Only a subsequent genuine same-ID detection can commit these observations.
"""
import numpy as np


def usable_pose(pose, box, previous=None):
    pose = np.asarray(pose)
    box = np.asarray(box)
    if pose.shape != (17, 3) or not np.isfinite(pose).all():
        return False
    valid = pose[:, 2] >= .30
    if valid.sum() < 8 or not valid[[5, 6, 11, 12]].all():
        return False
    torso = pose[[5, 6, 11, 12], :2]
    wh = box[2:] - box[:2]
    if (wh < 8).any() or (torso < box[:2] - .10*wh).any() or (torso > box[2:] + .10*wh).any():
        return False
    length = np.linalg.norm(torso[:2].mean(0)-torso[2:].mean(0))
    if length < 6:
        return False
    if previous is not None:
        old = np.asarray(previous)[[5,6,11,12],:2]
        scale = np.linalg.norm(old[:2].mean(0)-old[2:].mean(0))
        if scale < 6 or not .45 <= length / scale <= 1.8:
            return False
    return True


def stable_box(old, new):
    old, new = np.asarray(old), np.asarray(new)
    wh = old[2:] - old[:2]
    scale = max(1., np.linalg.norm(wh))
    return (np.linalg.norm((old[:2]+old[2:]-new[:2]-new[2:])/2) <= .10*scale
            and np.linalg.norm(new[2:]-new[:2]-wh) <= .15*scale)
