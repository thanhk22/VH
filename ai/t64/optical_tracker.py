"""Short-lived optical-flow box estimates, not a replacement for detection."""
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class FlowBox:
    box: tuple
    tracked_points: int
    predicted: bool = True


class OpticalTracker:
    def __init__(self, max_age=.75, max_width=320, min_points=8):
        self.max_age = max_age
        self.max_width = max_width
        self.min_points = min_points
        self.reset()

    def reset(self):
        self.gray = self.points = self.box = self.real_time = self.last_time = None
        self.shape = self.scale = None

    def _gray(self, frame):
        h, w = frame.shape[:2]
        scale = min(1., self.max_width / w)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        return cv2.resize(gray, (max(1, round(w*scale)), max(1, round(h*scale))),
                          interpolation=cv2.INTER_AREA), scale

    def seed(self, frame, box, now):
        """Call only with a genuine, identity-matched detection."""
        self.reset()
        gray, scale = self._gray(frame)
        h, w = gray.shape
        box = np.asarray(box, dtype=float) * scale
        if box.shape != (4,) or not np.isfinite(box).all():
            return False
        box = np.clip(box, 0, [w-1, h-1, w-1, h-1])
        x1, y1, x2, y2 = box.astype(int)
        if x2-x1 < 8 or y2-y1 < 8:
            return False
        # Avoid edges of ROI, which often contain static background.
        px, py = max(1, (x2-x1)//10), max(1, (y2-y1)//10)
        mask = np.zeros_like(gray)
        mask[y1+py:y2-py, x1+px:x2-px] = 255
        points = cv2.goodFeaturesToTrack(gray, maxCorners=60, qualityLevel=.015,
                                         minDistance=4, mask=mask)
        if points is None or len(points) < self.min_points:
            return False
        self.gray, self.points, self.box = gray, points, box
        self.real_time = self.last_time = now
        self.shape, self.scale = frame.shape[:2], scale
        return True

    def update(self, frame, now, *, camera_moving=False):
        """Run on successive frames. Reject servo motion; no artificial pose.
        Result is only a predicted ROI for display/re-detection, not fall evidence.
        """
        if self.gray is None:
            return None
        if (camera_moving or frame.shape[:2] != self.shape or now <= self.last_time
                or now-self.real_time > self.max_age or now-self.last_time > .25):
            self.reset()
            return None
        gray, scale = self._gray(frame)
        nxt, status, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.points, None)
        if nxt is None or status is None:
            self.reset(); return None
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, nxt, None)
        if back is None or reverse is None:
            self.reset(); return None
        old = self.points.reshape(-1, 2)
        new = nxt.reshape(-1, 2)
        ok = ((status.ravel() == 1) & (reverse.ravel() == 1)
              & np.isfinite(new).all(axis=1)
              & (np.linalg.norm(old-back.reshape(-1, 2), axis=1) < 1.5))
        if ok.sum() < self.min_points or ok.mean() < .5:
            self.reset(); return None
        mat, inliers = cv2.estimateAffinePartial2D(old[ok], new[ok], method=cv2.RANSAC,
                                                   ransacReprojThreshold=2.)
        if mat is None or inliers is None or inliers.sum() < self.min_points or inliers.mean() < .65:
            self.reset(); return None
        factor = np.hypot(mat[0,0], mat[1,0])
        if not .75 <= factor <= 1.33:
            self.reset(); return None
        x1,y1,x2,y2 = self.box
        corners = np.array([[x1,y1],[x2,y1],[x1,y2],[x2,y2]])
        moved = corners @ mat[:,:2].T + mat[:,2]
        h,w = gray.shape
        box = np.clip(np.r_[moved.min(0), moved.max(0)], 0, [w-1,h-1,w-1,h-1])
        if min(box[2:]-box[:2]) < 8:
            self.reset(); return None
        self.box, self.gray, self.last_time = box, gray, now
        self.points = new[ok][inliers.ravel().astype(bool)].reshape(-1,1,2).astype(np.float32)
        return FlowBox(tuple((box/scale).tolist()), len(self.points))
