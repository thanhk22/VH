"""Experimental V8: bounded event evidence, explicit uncertainty.
No confirmation from missing data, score alone, or unverified identity.
Geometry-only confirmation is opt-in for offline evaluation; not validated.
"""
from math import isfinite
from .temporal_filter import (observe, common, upright, stable, down_evidence,
                              TRANSITION, VERIFY)
from .temporal_v7 import TemporalV7, post_down

EVIDENCE_GAP = 2.5
SCORE_WINDOW = 3.0


def possible_transition(a,b):
    # Partial corroboration is a reason to review, never to confirm a fall.
    dt=b.t-a.t
    return 0 < dt <= TRANSITION and any(
        (y[0]-x[0])/x[2]>=.45 and (y[1]-x[1])/x[2]>=.10
        and (y[3]-x[3]>=25 or (b.height/a.height<=.75 and b.aspect/a.aspect>=1.25))
        for x,y in common(a,b))


def strong_transition(a, b):
    # Both anatomical sides, independently observed; strong drop, rotation,
    # and box shrink. Do not infer this from an optical-flow-only box.
    pairs = common(a,b)
    dt=b.t-a.t
    return (len(pairs)==2 and 0 < dt <= 1.0
            and b.height/a.height <= .75 and b.aspect/a.aspect >= 1.3
            and all((y[0]-x[0])/x[2]>=.95 and (y[1]-x[1])/x[2]>=.40
                    and y[3]>=55 and y[3]-x[3]>=30 for x,y in pairs))


class TemporalV8(TemporalV7):
    def __init__(self, geometry=False):
        self.geometry_enabled=geometry
        self.clear()

    def clear(self):
        super().clear()
        self.down_times=[]
        self.geometry_times=[]
        self.baseline_detector=False
        self.strong=False

    def _discard(self, uncertain=False):
        super()._discard(uncertain)
        self.down_times=[]
        self.geometry_times=[]
        self.baseline_detector=False
        self.strong=False

    def _prune(self,t):
        self.high=[x for x in self.high if 0 <= t-x <= SCORE_WINDOW]
        self.down_times=[x for x in self.down_times if 0 <= t-x <= SCORE_WINDOW]
        self.geometry_times=[x for x in self.geometry_times if 0 <= t-x <= SCORE_WINDOW]
        self.down_count=len(self.down_times)

    def miss(self,t=None,*,pose_gap=False):
        self.previous=None
        self.recovery_since=None
        if self.confirmed:
            self.status='FALL'; self.reason='V8: da xac nhan; mat pose'
            return
        if t is not None and isfinite(t):
            self.clock=max(t,self.clock if self.clock is not None else t)
        if self.candidate:
            if t is None or t-self.started>VERIFY or t-self.last_down>EVIDENCE_GAP:
                self._discard(True)
            else:
                self._prune(t)
                # A true identity/detection loss is not the same as a bad pose.
                # Require fresh scores after hard loss; verified pose gaps retain evidence.
                if not pose_gap:
                    self.high=[]; self.down_times=[]; self.geometry_times=[]; self.down_count=0; self.strong=False
        else:
            self.uncertain |= self.baseline is not None
            self.pose_bridge=bool(pose_gap and t is not None and self.baseline is not None
                                  and 0<t-self.baseline.t<=TRANSITION)
            if not self.pose_bridge: self.baseline=None
        self.status='THIEU DU LIEU'
        self.reason=f'V8: mat quan sat; down={self.down_count}; high={len(self.high)}'

    def clip_anchor(self,t,pose,box):
        if self.candidate: return self.anchor.t
        cur=observe(t,pose,box)
        if cur is not None and self.baseline is not None and (self.previous is not None or self.pose_bridge):
            if down_evidence(self.baseline,cur,rapid=True): return self.baseline.t
        return None

    def update(self,t,pose,box,score,threshold,*,detector=True):
        self.recovered=False
        if not isfinite(t) or (self.clock is not None and t<=self.clock): return self.confirmed
        cur=observe(t,pose,box)
        if cur is None:
            self.miss(t,pose_gap=True); return self.confirmed
        prev=self.previous
        self.clock=t; self.previous=cur
        if self.confirmed:
            if upright(cur):
                if self.recovery_since is None: self.recovery_since=t
                elif prev is not None and stable(prev,cur) and t-self.recovery_since>=.45:
                    self.clear(); self.previous=cur; self.clock=t; self.recovered=True
                    return False
            else: self.recovery_since=None
            self.status='FALL'; self.reason='V8: da xac nhan; giu su kien'; return True
        if self.candidate and (t-self.started>VERIFY or t-self.last_down>EVIDENCE_GAP):
            self._discard(True)
        if self.candidate and upright(cur):
            self._discard(True)
            self.reason='V8: tu the dung; huy nghi ngo'
        if not self.candidate and self.baseline is not None and (prev is not None or self.pose_bridge):
            if down_evidence(self.baseline,cur,rapid=True):
                self.anchor=self.baseline; self.started=self.last_down=t
                self.strong=bool(detector and self.baseline_detector and strong_transition(self.anchor,cur))
                self.baseline=None; self.high=[]; self.down_times=[]; self.down_count=0
                self.uncertain=False
            elif possible_transition(self.baseline,cur):
                self.uncertain=True
        self.pose_bridge=False
        if self.candidate:
            self._prune(t)
            if not post_down(self.anchor,cur):
                self.status='THIEU DU LIEU'
                self.reason=f'V8: pose sau nga khong ro; giu down={self.down_count}; high={len(self.high)}'
                return False
            self.last_down=t
            scored=score is not None and isfinite(score) and 0<=score<=1
            good=scored and score>=threshold
            # Replay without classifier can inform geometry but not count as a
            # scored observation for either confirmation path.
            if scored: self.down_times.append(t)
            if scored and detector: self.geometry_times.append(t)
            if good: self.high.append(t)
            self.down_count=len(self.down_times)
            ai=good and self.down_count>=2 and len(self.high)>=2 and self.high[-1]-self.high[0]>=.25
            geom=(self.geometry_enabled and self.strong and scored and detector and len(self.geometry_times)>=3
                  and self.geometry_times[-1]-self.geometry_times[0]>=.65)
            self.confirmed=bool(ai or geom)
            self.status='FALL' if self.confirmed else 'CHUA XAC NHAN'
            self.reason=f'V8: route={"ai" if ai else "geometry_trial" if geom else "pending"}; down={self.down_count}; high={len(self.high)}; age={t-self.started:.2f}s; strong={int(self.strong)}; geom_n={len(self.geometry_times)}'
            return self.confirmed
        if prev is not None and stable(prev,cur):
            self.baseline=cur; self.baseline_detector=detector; self.uncertain=False
            self.reason='V8: moc dung on dinh'
        elif self.baseline is not None and t-self.baseline.t>TRANSITION:
            self.baseline=None
        self.status='THIEU DU LIEU' if self.uncertain else 'NORMAL'
        if self.uncertain: self.reason='V8: thieu lich su chuyen tu the; can kiem tra'
        elif not upright(cur): self.reason='V8: khong thay chuyen nhanh; khong bao nga chi vi nam'
        return False
