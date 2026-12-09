"""Experimental event filter for sparse real pose observations; per verified track.
No clinical thresholds. No alarm based on score alone or on a predicted box.
"""
from dataclasses import dataclass
from math import atan2, degrees, isfinite
import numpy as np

MAX_GAP = 1.0
TRANSITION = 1.25
VERIFY = 8.0

@dataclass
class Observation:
    t: float
    sides: dict
    height: float
    aspect: float


def observe(t, pose, box):
    p, b = np.asarray(pose), np.asarray(box)
    if (p.shape != (17,3) or b.shape != (4,) or not np.isfinite(p).all()
            or not np.isfinite(b).all() or not isfinite(t)):
        return None
    w,h = b[2:]-b[:2]
    if min(w,h) < 12:
        return None
    sides = {}
    for s,k in ((5,11),(6,12)):
        pts = p[[s,k],:2]
        if min(p[[s,k],2]) < .30:
            continue
        margin = .18*np.array([w,h])
        if (pts < b[:2]-margin).any() or (pts > b[2:]+margin).any():
            continue
        d = pts[0]-pts[1]
        length = float(np.linalg.norm(d))
        if length >= 8:
            sides[s] = (float(pts[0,1]),float(pts[1,1]),length,
                        degrees(atan2(abs(d[0]),abs(d[1]))))
    return Observation(t,sides,float(h),float(w/h)) if sides else None


def upright(o):
    return o is not None and max(v[3] for v in o.sides.values()) <= 40 and o.aspect <= 1.0


def common(a,b):
    return [(a.sides[k],b.sides[k]) for k in a.sides.keys() & b.sides.keys()]


def stable(a,b):
    if not upright(a) or not upright(b) or not 0 < b.t-a.t <= MAX_GAP:
        return False
    pairs=common(a,b)
    return bool(pairs) and all(abs(y[0]-x[0]) <= .25*x[2] and abs(y[1]-x[1]) <= .25*x[2]
                               and .7 <= y[2]/x[2] <= 1.4 for x,y in pairs)


def down_evidence(a,b, rapid=False):
    """Compare like anatomical sides only. Multiple corroborating geometric cues."""
    dt=b.t-a.t
    pairs=common(a,b)
    if dt<=0 or not pairs:
        return False
    if rapid and dt>TRANSITION:
        return False
    votes=[]
    for x,y in pairs:
        sh=(y[0]-x[0])/x[2]; hp=(y[1]-x[1])/x[2]
        descent=sh>=.60 and hp>=.20 and (sh+hp)/2>=.48
        rotate=y[3]>=50 and y[3]-x[3]>=25
        shrink=b.height/a.height<=.78 and b.aspect/a.aspect>=1.25
        foreshorten=y[2]/x[2]<=.65 and b.height/a.height<=.68 and b.aspect>=.95
        # A pure box change, pure tilt, or pure score is not enough.
        yes=descent and (rotate or foreshorten) and (shrink or (sh>=.90 and hp>=.40))
        if rapid:
            yes = yes and (sh+hp)/(2*dt)>=1.10
        votes.append(yes)
    return all(votes)


class TemporalFilter:
    def __init__(self):
        self.clear()

    def clear(self):
        self.previous=self.baseline=self.anchor=self.started=None
        self.last_down=None
        self.high=[]
        self.down_count=0
        self.recovery_since=None
        self.confirmed=False
        self.recovered=False
        self.uncertain=False
        self.reason='Cho tu the dung/on dinh'
        self.status='NORMAL'

    @property
    def candidate(self):
        return self.anchor is not None and not self.confirmed

    def _discard(self, uncertain=False):
        self.anchor=self.started=self.baseline=self.last_down=None
        self.high=[]; self.down_count=0
        self.uncertain=uncertain

    def miss(self,t=None):
        # A missing observation cannot create a new event. Preserve only an
        # already witnessed transition for a bounded short gap; require fresh
        # down observations/scores afterwards.
        if self.confirmed:
            self.recovery_since=None
            self.previous=None
            return
        if not self.candidate:
            self.uncertain |= self.baseline is not None
            self.baseline=None
        elif t is not None and (t-self.started>VERIFY or t-self.last_down>MAX_GAP):
            self._discard(True)
        self.previous=None
        self.high=[]; self.down_count=0
        self.recovery_since=None
        self.status='THIEU DU LIEU'
        self.reason='Mat pose; khong tao bang chung moi'

    def update(self,t,pose,box,score,threshold):
        self.recovered=False
        cur=observe(t,pose,box)
        if cur is None:
            self.miss(t)
            return self.confirmed
        prev=self.previous
        if prev is not None and t<=prev.t:
            self.miss(); return self.confirmed
        if prev is not None and t-prev.t>MAX_GAP:
            self.miss(t); prev=None
        self.previous=cur
        if self.confirmed:
            if upright(cur):
                if self.recovery_since is None: self.recovery_since=t
                elif t-self.recovery_since>=.45 and stable(prev,cur):
                    self.clear(); self.previous=cur; self.recovered=True
                    return False
            else:
                self.recovery_since=None
            self.status='FALL'; self.reason='Da xac nhan; giu su kien'
            return True
        if self.candidate and (t-self.started>VERIFY or t-self.last_down>MAX_GAP):
            self._discard(True)
            self.reason='Het cua so xac minh'
        if self.candidate:
            if not down_evidence(self.anchor,cur):
                self._discard(True)
                self.reason='Tu the sau chuyen dong khong con phu hop'
            else:
                self.last_down=t
        elif self.baseline is not None and prev is not None and down_evidence(self.baseline,cur,rapid=True):
            self.anchor=self.baseline; self.started=self.last_down=t
            self.baseline=None; self.high=[]; self.down_count=0
            self.uncertain=False
        if self.candidate:
            self.down_count+=1
            good=score is not None and isfinite(score) and threshold<=score<=1
            self.high=[x for x in self.high if t-x<=2.5]
            if good: self.high.append(t)
            self.confirmed=(good and self.down_count>=2 and len(self.high)>=2
                            and self.high[-1]-self.high[0]>=.25)
            self.status='FALL' if self.confirmed else 'CHUA XAC NHAN'
            self.reason=f'Chuyen nhanh da ghi nhan; down={self.down_count}; high={len(self.high)}; age={t-self.started:.2f}s'
            return self.confirmed
        if prev is not None and stable(prev,cur):
            self.baseline=cur; self.uncertain=False
            self.reason='Da co moc tu the on dinh'
        elif self.baseline is not None and t-self.baseline.t>TRANSITION:
            self.baseline=None
        self.status='THIEU DU LIEU' if self.uncertain else 'NORMAL'
        if not self.uncertain and not upright(cur): self.reason='Khong thay chuyen nhanh; khong bao nga chi vi nam'
        return False
