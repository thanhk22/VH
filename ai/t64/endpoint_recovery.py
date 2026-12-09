"""Experimental sparse endpoint evidence, separate from the legacy motion gate.

No evidence is transferred across missing observations or identities. Two actual
upright poses and at least two down poses with high scores are required. This
cannot distinguish an intentional fast lie from a fall; review mode is preferred.
Thresholds are engineering starting points, not validated clinical thresholds.
"""
from dataclasses import dataclass
from math import atan2, degrees, hypot, isfinite
import numpy as np


@dataclass(frozen=True)
class Sample:
    time: float
    shoulder_y: float
    hip_y: float
    length: float
    tilt: float
    height: float
    aspect: float


def sample(now, pose, box):
    p, b = np.asarray(pose), np.asarray(box)
    if (p.shape != (17, 3) or b.shape != (4,) or not np.isfinite(p).all()
            or not np.isfinite(b).all() or min(p[[5,6,11,12],2]) < .45):
        return None
    w,h = b[2:]-b[:2]
    if w < 12 or h < 20:
        return None
    pts = p[[5,6,11,12],:2]
    if (pts < b[:2]-.15*np.array([w,h])).any() or (pts > b[2:]+.15*np.array([w,h])).any():
        return None
    sh, hp = pts[:2].mean(0), pts[2:].mean(0)
    length = hypot(*(sh-hp))
    if length < 12:
        return None
    return Sample(now, float(sh[1]), float(hp[1]), length,
                  degrees(atan2(abs(sh[0]-hp[0]), abs(sh[1]-hp[1]))), float(h), float(w/h))


def upright(a):
    return a.tilt <= 35 and a.aspect <= .95


def stable_upright(a,b):
    return (upright(a) and upright(b) and .10 <= b.time-a.time <= .9
            and abs(b.shoulder_y-a.shoulder_y) <= .22*a.length
            and abs(b.hip_y-a.hip_y) <= .22*a.length
            and .75 <= b.length/a.length <= 1.35)


def geometry(old, new):
    sh = (new.shoulder_y-old.shoulder_y)/old.length
    hp = (new.hip_y-old.hip_y)/old.length
    return (sh >= .95 and hp >= .40 and (sh+hp)/2 >= .85
            and new.tilt >= 65 and new.tilt-old.tilt >= 40
            and new.height/old.height <= .75 and new.aspect >= 1.10
            and .60 <= new.length/old.length <= 1.50)


class EndpointRecovery:
    def __init__(self):
        self.clear()

    def clear(self):
        self.previous = None
        self.armed = False
        self.anchor = self.started = None
        self.high_times = []
        self.down_count = 0
        self.reason = 'Cho hai pose dung on dinh'
        self.candidate = False

    def update(self, now, pose, box, score, threshold):
        cur = sample(now, pose, box)
        prev = self.previous
        if cur is None or (prev is not None and not 0 < now-prev.time <= .90):
            self.clear()
            self.previous = cur
            self.reason = 'Pose yeu hoac khoang quan sat qua lon'
            return False
        self.previous = cur
        if self.anchor is not None:
            if now-self.started > 3.0 or not geometry(self.anchor, cur):
                self.clear()
                self.previous = cur
                self.reason = 'Het cua so hoac tu the sau nga khong lien tuc'
                return False
        elif prev is not None and self.armed and .35 < now-prev.time <= .85 and geometry(prev,cur):
            sh = (cur.shoulder_y-prev.shoulder_y)/prev.length
            hp = (cur.hip_y-prev.hip_y)/prev.length
            if (sh+hp)/(2*(now-prev.time)) >= 1.60:
                self.anchor, self.started = prev, now
                self.armed = False
        if self.anchor is None:
            self.armed = prev is not None and stable_upright(prev, cur)
            self.reason = 'Da co moc dung' if self.armed else 'Chua co chuyen dung-nam du manh'
            return False
        self.candidate = True
        self.down_count += 1
        high = score is not None and isfinite(score) and threshold <= score <= 1
        if high:
            self.high_times.append(now)
        ready = (high and self.down_count >= 2 and len(self.high_times) >= 2
                 and self.high_times[-1]-self.high_times[0] >= .25)
        self.reason = ('Hai dau mut manh + hai diem Fall cao' if ready else
                       f'Nghi nga: down={self.down_count}, high={len(self.high_times)}; can kiem tra')
        return ready
