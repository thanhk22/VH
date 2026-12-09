"""Experimental V6 ROI scheduler helpers. Actual RTMPose samples only."""
import numpy as np
from .temporal_filter import observe, common

DETECT_INTERVAL = .85
MAX_PENDING = 4
MIN_POSE_INTERVAL = .075


def valid_roi_pose(t, pose, box, previous=None):
    p = np.asarray(pose)
    cur = observe(t, p, box)
    if cur is None or np.count_nonzero(p[:, 2] >= .25) < 8:
        return False
    if previous is None:
        return True
    pt, pb, pp = previous
    old = observe(pt, pp, pb)
    if old is None or not 0 < t-pt <= .8:
        return False
    pairs = common(old, cur)
    return bool(pairs) and all(.45 <= b[2]/a[2] <= 1.8 for a,b in pairs)
