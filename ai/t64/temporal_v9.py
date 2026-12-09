"""AI-first fall trial. No shoulder/hip drop, body length or speed gates.
Only coarse posture history corroborates a new event; uncertainty is explicit.
Thresholds are engineering trial values, not clinically validated.
"""
from dataclasses import dataclass
from math import atan2, degrees, isfinite
import numpy as np

EVIDENCE_GAP = 2.5
SCORE_WINDOW = 3.0
TRANSITION = 2.0
VERIFY = 8.0
MIN_HIGH_SPAN = .25
SLOW_SPAN = 1.0

@dataclass(frozen=True)
class Posture:
    t: float
    kind: str


def posture(t, pose, box):
    """Coarse cues, not required anatomical displacement or matched sides.
    A visible torso is preferred; a wide box is fallback if torso is absent.
    An upright torso with wide box is ambiguous (e.g. sitting), not lying.
    """
    p,b=np.asarray(pose),np.asarray(box)
    if (p.shape!=(17,3) or b.shape!=(4,) or not np.isfinite(p).all()
            or not np.isfinite(b).all() or not isfinite(t)):
        return Posture(t,'unknown')
    w,h=b[2:]-b[:2]
    if min(w,h)<12: return Posture(t,'unknown')
    angles=[]
    for s,k in ((5,11),(6,12)):
        if min(p[s,2],p[k,2])>=.30:
            d=p[s,:2]-p[k,:2]
            if np.linalg.norm(d)>=4:
                angles.append(degrees(atan2(abs(d[0]),abs(d[1]))))
    if angles:
        # One credible side can support lying; no all-sides veto.
        if max(angles)>=55: return Posture(t,'lying')
        if max(angles)<=30 and w/h<=1.10: return Posture(t,'upright')
        return Posture(t,'middle' if max(angles)>30 else 'unknown')
    if w/h>=1.25: return Posture(t,'lying')
    return Posture(t,'unknown')


class TemporalV9:
    def __init__(self): self.clear()

    def clear(self):
        self.previous=self.baseline=self.anchor=self.started=self.last_down=None
        self.clock=None
        self.high=[]; self.down_count=0
        self.lying_seen=False
        self.confirmed=self.recovered=self.uncertain=False
        self.needs_link=False
        self.upright_since=None; self.upright_n=0
        self.middle_since=None; self.middle_n=0
        self.known_rest=False
        self.status='THIEU DU LIEU'; self.reason='V9: chua co lich su tu the'

    @property
    def candidate(self): return self.anchor is not None and not self.confirmed

    def _discard(self):
        self.anchor=self.started=self.last_down=self.baseline=None
        self.high=[]; self.down_count=0; self.lying_seen=False
        self.uncertain=True
        self.upright_since=None; self.upright_n=0
        self.middle_since=None; self.middle_n=0
        self.known_rest=False

    def _prune(self,t):
        self.high=[x for x in self.high if 0<=t-x<=SCORE_WINDOW]
        self.down_count=len(self.high)
        if self.candidate and (t-self.started>VERIFY or t-self.last_down>EVIDENCE_GAP):
            self._discard()
        if self.baseline is not None and t-self.baseline.t>EVIDENCE_GAP:
            self.baseline=None

    def miss(self,t=None,*,pose_gap=False):
        self.recovered=False; self.previous=None
        self.upright_since=None; self.upright_n=0
        self.middle_since=None; self.middle_n=0
        if not pose_gap:
            self.needs_link=True
            self.high=[]; self.down_count=0; self.lying_seen=False
            self.known_rest=False
        if t is not None and isfinite(t):
            self.clock=max(t,self.clock if self.clock is not None else t)
            self._prune(t)
        else:
            self._discard()
        self.uncertain=True
        self.status='FALL' if self.confirmed else 'THIEU DU LIEU'
        self.reason='V9: mat quan sat; khong tao bang chung moi'

    def relink(self,verified):
        if self.needs_link:
            self.needs_link=False
            if not verified:
                self.clear(); self.uncertain=True

    def clip_anchor(self,t,pose,box):
        if self.candidate: return self.anchor.t
        if self.baseline is not None and 0<t-self.baseline.t<=TRANSITION:
            if posture(t,pose,box).kind in ('lying','middle'): return self.baseline.t
        return None

    def update(self,t,pose,box,score,threshold,*,detector=True):
        self.recovered=False
        if not isfinite(t) or (self.clock is not None and t<=self.clock): return self.confirmed
        # Direct use after hard loss must explicitly verify association.
        if self.needs_link: self.relink(False)
        prev=self.previous
        self.clock=t; self._prune(t)
        cur=posture(t,pose,box); self.previous=cur
        good=score is not None and isfinite(score) and threshold<=score<=1
        valid_score=score is not None and isfinite(score) and 0<=score<=1
        if cur.kind=='upright':
            if prev is None or prev.kind!='upright' or t-prev.t>1.0:
                self.upright_since=t; self.upright_n=1
            else: self.upright_n+=1
        else:
            self.upright_since=None; self.upright_n=0
        stable_up=self.upright_n>=2 and t-self.upright_since>=.35
        if self.confirmed:
            if stable_up and valid_score and not good:
                self.clear(); self.clock=t; self.previous=cur; self.baseline=cur
                self.recovered=True; self.status='NORMAL'; self.reason='V9: hoi phuc duoc quan sat'
                return False
            self.status='FALL'; self.reason='V9: giu su kien da xac nhan'; return True
        if cur.kind!='lying': self.known_rest=False
        if cur.kind=='upright':
            if stable_up and valid_score and not good:
                self._discard(); self.uncertain=False; self.baseline=cur
                # Preserve continuous upright run so baseline tracks latest pose.
                self.upright_since=t-.35; self.upright_n=2
            self.middle_since=None; self.middle_n=0
        elif cur.kind=='middle':
            if prev is None or prev.kind!='middle' or t-prev.t>1.0:
                self.middle_since=t; self.middle_n=1
            else: self.middle_n+=1
            if (not self.candidate and good and self.baseline is not None
                    and 0<t-self.baseline.t<=TRANSITION):
                self.anchor=self.baseline; self.started=self.last_down=t
                self.baseline=None; self.uncertain=False
        elif cur.kind=='lying':
            slow=(self.middle_since is not None and self.middle_n>=2 and t-self.middle_since>=SLOW_SPAN
                  and prev is not None and prev.kind=='middle' and t-prev.t<=1.0)
            if slow:
                self._discard(); self.uncertain=False; self.known_rest=True
                self.reason='V9: quan sat chuyen tu the tu tu; khong tu dong bao nga'
            elif not self.candidate and self.baseline is not None and 0<t-self.baseline.t<=TRANSITION:
                self.anchor=self.baseline; self.started=self.last_down=t
                self.baseline=None; self.known_rest=False; self.uncertain=False
            self.middle_since=None; self.middle_n=0
        if self.candidate:
            # A single coarse lying cue suffices; two fresh high model scores
            # on changed posture are required. Unknown pose adds no evidence.
            if cur.kind=='lying':
                self.lying_seen=True; self.last_down=t
            if good and cur.kind in ('lying','middle'):
                self.high.append(t)
            self.down_count=len(self.high)
            if (self.lying_seen and cur.kind in ('lying','middle') and good
                    and len(self.high)>=2 and self.high[-1]-self.high[0]>=MIN_HIGH_SPAN):
                self.confirmed=True; self.status='FALL'; self.reason='V9: AI + lich su chuyen tu the; high='+str(len(self.high)); return True
            self.status='CHUA XAC NHAN'; self.reason=f'V9: nghi nga; posture={cur.kind}; high={len(self.high)}; age={t-self.started:.2f}s'
            return False
        if good:
            self.status='CHUA XAC NHAN' if not self.known_rest else 'NAM - KHONG CO SU KIEN NGA'
            self.reason=f'V9: diem AI cao; posture={cur.kind}; '+('da quan sat nam tu tu' if self.known_rest else 'chua du lich su xac nhan')
        elif self.uncertain or not valid_score or cur.kind=='unknown':
            self.status='THIEU DU LIEU'; self.reason=f'V9: chua du bang chung; posture={cur.kind}'
        else:
            self.status='NORMAL'; self.reason=f'V9: AI duoi nguong; posture={cur.kind}'
        return False
