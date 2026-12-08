from collections import deque
import numpy as np
from .motion_filter import MotionFilter

WINDOW = 64

def overlap(a, b):
    size = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    area = np.prod(size)
    union = np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - area
    return area / max(union, 1)


class CameraTest:
    def __init__(self, vision, classifier, threshold):
        self.vision = vision
        self.classifier = classifier
        self.threshold = threshold
        self.frames = deque(maxlen=WINDOW)
        self.motion = MotionFilter()
        self.last_box = None
        self.last_seen = None

    def clear(self):
        self.frames.clear()
        self.motion = MotionFilter()
        self.last_box = self.last_seen = None

    def miss(self, reason):
        self.motion.pause()
        self.motion.reason = reason
        return reason, None, None

    def step(self, image, now, box):
        if self.last_seen is not None and now - self.last_seen > 1.0:
            self.clear()
        if self.last_box is not None and overlap(self.last_box, box) < 0.08:
            # Boxes can rotate from tall to wide in one frame of a fall.
            # Keep the same track only within a local neighbourhood for a short gap.
            old = self.last_box
            old_size = old[2:] - old[:2]
            size = box[2:] - box[:2]
            shift = np.linalg.norm((old[:2] + old[2:] - box[:2] - box[2:]) / 2)
            scale = min(np.linalg.norm(old_size), np.linalg.norm(size))
            if now - self.last_seen > 0.50 or shift > 0.70 * scale:
                self.clear()
        pose = self.vision.keypoints(image, box)
        visible = pose[:, 2] >= 0.25
        if not np.isfinite(pose).all() or visible.sum() < 8 or visible[11:13].sum() == 0:
            return self.miss("Khung xuong chua ro - lui lai")
        self.frames.append(pose)
        self.last_box, self.last_seen = box, now
        # ready = len(self.frames) == WINDOW
        ready = len(self.frames) >= 5
        score = self.classifier.probability(self.frames) if ready else None
        high = ready and score >= self.threshold
        alarm = self.motion.update(now, pose, box, high)
        if not ready:
            return "Đang theo dõi", None, pose
        if alarm is None:
            return "THIEU DU LIEU", score, pose
        if alarm:
            return "FALL", score, pose
        if high:
            return "CHUA XAC NHAN", score, pose
        return "NORMAL", score, pose


