"""Experimental same-track event filter; real poses and actual model scores only.
No clinical validation. Preserve a witnessed descent through bounded uncertainty.
"""
from math import isfinite
from .temporal_filter import (TemporalFilter, observe, common, upright, stable,
                              down_evidence, MAX_GAP, TRANSITION, VERIFY)

POST_GAP = 1.6  # seconds since last trustworthy down observation


def post_down(anchor, cur):
    """A weaker *post-event* test, never sufficient to create a new event.
    At least one matching anatomical side, with low torso and corroborating
    tilt/box geometry. A second reliable side must not contradict it.
    """
    pairs = common(anchor, cur)
    if not pairs:
        return False
    votes = []
    for a,b in pairs:
        sh = (b[0]-a[0])/a[2]
        hp = (b[1]-a[1])/a[2]
        votes.append(sh >= .45 and hp >= .15 and
                     (b[3]>=45 or (cur.height/anchor.height<=.72 and
                                   cur.aspect/anchor.aspect>=1.2)))
    return all(votes)


class TemporalV7(TemporalFilter):
    def clear(self):
        super().clear()
        self.clock = None
        self.last_unknown = None
        self.pose_bridge = False

    def clip_anchor(self, t, pose, box):
        """For early event-local scoring, not a separate confirmation gate."""
        if self.candidate:
            return self.anchor.t
        cur=observe(t,pose,box)
        if (cur is not None and self.baseline is not None and self.previous is not None
                and 0<t-self.previous.t<=MAX_GAP and down_evidence(self.baseline,cur,rapid=True)):
            return self.baseline.t
        return None

    def miss(self, t=None, *, pose_gap=False):
        # A missing pose or track cannot create a descent. No reuse of high
        # scores across a missing observation; a witnessed descent can survive.
        if t is not None and isfinite(t):
            self.clock = max(t, self.clock if self.clock is not None else t)
        self.previous=None
        self.recovery_since=None
        if self.confirmed:
            self.status='FALL'; self.reason='Da xac nhan; mat pose tam thoi'
            return
        if self.candidate:
            if t is None or t-self.started>VERIFY or t-self.last_down>POST_GAP:
                self._discard(True)
        else:
            self.uncertain |= self.baseline is not None
            # A weak pose within an identity-verified detection is different
            # from losing the person. Keep the standing baseline only for a
            # very short gap; a later real pose must satisfy rapid geometry.
            self.pose_bridge = bool(pose_gap and t is not None and self.baseline is not None
                                    and 0 < t-self.baseline.t <= MAX_GAP)
            if not self.pose_bridge:
                self.baseline=None
        self.high=[]; self.down_count=0
        self.status='THIEU DU LIEU'
        self.reason='Mat pose; giu su kien da ghi nhan co gioi han' if self.candidate else 'Mat pose; khong co bang chung chuyen nhanh'

    def update(self,t,pose,box,score,threshold):
        self.recovered=False
        if not isfinite(t) or (self.clock is not None and t<=self.clock):
            return self.confirmed  # duplicate/reordered samples cannot count
        cur=observe(t,pose,box)
        if cur is None:
            self.miss(t); return self.confirmed
        prev=self.previous
        if prev is not None and t-prev.t>MAX_GAP:
            # Preserve witnessed event, but require fresh confirmations.
            self.miss(t); prev=None
        self.clock=t
        self.previous=cur
        bridged = self.pose_bridge and self.baseline is not None and 0<t-self.baseline.t<=MAX_GAP
        if self.pose_bridge and not bridged:
            self.baseline=None
        self.pose_bridge=False
        if self.confirmed:
            if upright(cur):
                if self.recovery_since is None: self.recovery_since=t
                elif prev is not None and stable(prev,cur) and t-self.recovery_since>=.45:
                    self.clear(); self.previous=cur; self.clock=t; self.recovered=True
                    return False
            else: self.recovery_since=None
            self.status='FALL'; self.reason='Da xac nhan; giu su kien'
            return True
        if self.candidate and (t-self.started>VERIFY or t-self.last_down>POST_GAP):
            self._discard(True)
            self.reason='Het cua so xac minh V7'
        if self.candidate:
            if upright(cur):
                self._discard(True)
                self.reason='Da tro lai tu the dung; huy nghi ngo'
            elif not post_down(self.anchor,cur):
                # Unknown geometry is not a veto, but cannot count toward alarm.
                self.high=[]; self.down_count=0; self.last_unknown=t
                self.status='THIEU DU LIEU'
                self.reason='Da ghi nhan chuyen nhanh; cho pose sau nga ro hon'
                return False
            else:
                self.last_down=t
        elif self.baseline is not None and (prev is not None or bridged) and down_evidence(self.baseline,cur,rapid=True):
            self.anchor=self.baseline; self.started=self.last_down=t
            self.baseline=None; self.high=[]; self.down_count=0; self.uncertain=False
        if self.candidate:
            self.down_count+=1
            good=score is not None and isfinite(score) and threshold<=score<=1
            self.high=[x for x in self.high if t-x<=2.5]
            if good: self.high.append(t)
            self.confirmed=bool(good and self.down_count>=2 and len(self.high)>=2 and self.high[-1]-self.high[0]>=.25)
            self.status='FALL' if self.confirmed else 'CHUA XAC NHAN'
            self.reason=f'V7 chuyen nhanh; down={self.down_count}; high={len(self.high)}; age={t-self.started:.2f}s'
            return self.confirmed
        if prev is not None and stable(prev,cur):
            self.baseline=cur; self.uncertain=False
            self.reason='Da co moc tu the on dinh'
        elif self.baseline is not None and t-self.baseline.t>TRANSITION:
            self.baseline=None
        self.status='THIEU DU LIEU' if self.uncertain else 'NORMAL'
        if not self.uncertain and not upright(cur): self.reason='Khong thay chuyen nhanh; khong bao nga chi vi nam'
        return False
