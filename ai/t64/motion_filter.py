"""Time-based confirmation of a fall from COCO shoulder and hip coordinates."""
from collections import deque
from dataclasses import dataclass
from math import atan2, degrees, hypot

import numpy as np


@dataclass(frozen=True)
class Torso:
    time: float
    shoulder_y: float
    hip_y: float
    length: float
    tilt: float
    height: float
    aspect: float


# Seconds between usable torso observations (capture timestamps).
DENSE_GAP = 0.35
SPARSE_GAP = 0.50
EVIDENCE_GRACE = 0.80


class MotionFilter:
    """One tracked person. Time is in seconds, distances in pre-drop torso lengths."""
    def __init__(self, temporal_scores=False, sparse_mode=False):
        self.temporal_scores = temporal_scores
        self.sparse_mode = sparse_mode
        self.reset()

    def reset(self):
        self.last_sample = None
        self.raw = deque(maxlen=3)
        self.history = deque()
        self.anchor = None
        self.triggered = None
        self.low_since = None
        self.down_samples = 0
        self.high_since = None
        self.high_hits = deque(maxlen=16)
        self.recovery_since = None
        self.confirmed = False
        self.reason = "Cho chuyen dong"
        self.speed = None
        self.tilt = None

    def pause(self):
        # Do not infer movement across occlusion or carry confirmation timers across it.
        self.down_samples = 0
        self.raw.clear()
        self.history.clear()
        self.high_hits.clear()
        self.low_since = self.high_since = self.recovery_since = None
        self.reason = "Thieu moc vai/hong"
        self.speed = self.tilt = None

    def _torso(self, t, pose, box):
        pose, box = np.asarray(pose), np.asarray(box)
        if (pose.shape != (17,3) or box.shape != (4,) or not np.isfinite(pose).all()
                or not np.isfinite(box).all() or np.any(box[2:] - box[:2] < 4)):
            return None
        available = [(s, h) for s, h in ((5, 11), (6, 12))
                     if min(pose[s, 2], pose[h, 2]) >= 0.30]
        if not available:
            return None
        shoulders = pose[[s for s, h in available], :2].mean(axis=0)
        hips = pose[[h for s, h in available], :2].mean(axis=0)
        while self.raw and t - self.raw[0][0] > DENSE_GAP:
            self.raw.popleft()
        self.raw.append((t, np.r_[shoulders, hips, box[2:] - box[:2]]))
        sx, sy, hx, hy, w, h = np.median([v for _, v in self.raw], axis=0)
        length = hypot(sx - hx, sy - hy)
        if length < 4 or h < 4:
            return None
        return Torso(t, sy, hy, length, degrees(atan2(abs(sx - hx), abs(sy - hy))), h, w / h)

    def _find_drop(self, current):
        best_speed, best_anchor = 0.0, None
        for old in self.history:
            dt = current.time - old.time
            if not 0.22 <= dt <= 0.85 or old.tilt > 50:
                continue
            shoulder_drop = (current.shoulder_y - old.shoulder_y) / old.length
            hip_drop = (current.hip_y - old.hip_y) / old.length
            distance = (shoulder_drop + hip_drop) / 2
            # At sparse cadence, two endpoint poses cannot establish a rapid drop.
            # Require a separately observed intermediate shoulder and hip descent.
            segment = [p for p in self.history if p.time >= old.time] + [current]
            sparse = any(b.time - a.time > DENSE_GAP for a, b in zip(segment, segment[1:]))
            if sparse and not any(
                0.15 * shoulder_drop < (p.shoulder_y - old.shoulder_y) / old.length < 0.85 * shoulder_drop
                and 0.15 * hip_drop < (p.hip_y - old.hip_y) / old.length < 0.85 * hip_drop
                for p in segment[1:-1]
            ):
                continue
            speed = distance / dt
            if distance >= 0.50 and shoulder_drop >= 0.45 and hip_drop >= 0.12 and speed > best_speed:
                best_speed, best_anchor = speed, old
        self.speed = best_speed
        return best_anchor if best_speed >= 1.10 else None

    def _down(self, current):
        old = self.anchor
        lowered = (current.shoulder_y - old.shoulder_y) / old.length >= 0.45
        sideways = current.tilt >= 55 and current.tilt - old.tilt >= 22
        foreshortened = (current.length <= 0.62 * old.length and
                         current.height <= 0.68 * old.height and current.aspect >= 1.0)
        return lowered and (sideways or foreshortened)

    def update(self, now, pose, box, high_score):
        if self.last_sample is not None:
            gap = now - self.last_sample
            if gap <= 0 or gap > EVIDENCE_GRACE:
                self.reset()
            elif not self.sparse_mode and gap > SPARSE_GAP:
                # Keep only a drop already witnessed before the gap. Timers for
                # lying posture and high model scores must start afresh.
                self.pause()
        cur = self._torso(now, pose, box)
        if cur is None:
            self.pause()
            return None
        self.last_sample = now
        self.tilt = cur.tilt
        while self.history and now - self.history[0].time > 0.85:
            self.history.popleft()
        reference = self._find_drop(cur)
        self.history.append(cur)

        if self.confirmed:
            if self._down(cur):
                self.recovery_since = None
            elif self.recovery_since is None:
                self.recovery_since = now
            elif now - self.recovery_since >= 0.45:
                self.reset()
                return False
            self.reason = "Da xac nhan ha nhanh va nam"
            return True

        if self.anchor is None and reference is not None:
            self.anchor, self.triggered = reference, now
        if self.anchor is None:
            self.reason = "Chua thay than nguoi ha nhanh"
            return False

        down = self._down(cur)
        if down:
            self.down_samples += 1
            if self.low_since is None:
                self.low_since = now
        else:
            self.down_samples = 0
            self.low_since = self.high_since = None
            self.high_hits.clear()

        if down and high_score:
            self.high_hits.append(now)
            if self.high_since is None:
                self.high_since = now
        else:
            self.high_since = None

        # Require low posture soon after the drop, then allow the clip-level score to catch up.
        while self.high_hits and now - self.high_hits[0] > (1.1 if self.sparse_mode else 0.65):
            self.high_hits.popleft()
        low_onset = now if self.low_since is None else self.low_since
        if low_onset - self.triggered > 1.2 or now - self.triggered > 3.0:
            self.anchor = self.triggered = self.low_since = self.high_since = None
            self.down_samples = 0
            self.high_hits.clear()
            self.reason = "Het khoang xac nhan"
            return False

        # A large, rapid displacement and rotation give stronger evidence before the
        # person reaches the edge of the image. Legacy paths require current high score.
        # Optional temporal path requires two real high scores in the same down episode.
        remembered = (self.temporal_scores and down and len(self.high_hits) >= 2
                      and self.high_hits[-1] - self.high_hits[0] >= 0.12
                      and now - self.low_since >= 0.26)
        if self.high_since is None and not remembered:
            self.reason = "Cho diem mo hinh va tu the nam"
            return False
        down_time = now - self.low_since
        delta = (cur.shoulder_y + cur.hip_y - self.anchor.shoulder_y - self.anchor.hip_y)
        distance = delta / (2 * self.anchor.length)
        decisive_drop = (down_time >= 0.12 and cur.tilt >= 65 and cur.tilt - self.anchor.tilt >= 45
                         and distance >= 1.25 and distance / (now - self.anchor.time) >= 2.2)
        sustained = (self.high_since is not None and down_time >= 0.26
                     and now - self.high_since >= 0.12)
        if ((high_score and decisive_drop) or sustained or remembered) and (not self.sparse_mode or self.down_samples >= 2):
            self.confirmed = True
            self.reason = "Da xac nhan ha nhanh va nam"
            return True
        self.reason = "Cho xac nhan tu the sau khi ha nhanh"
        return False
