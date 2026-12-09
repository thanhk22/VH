"""Conservative event adapter. One instance per verified person, not per box.
Default mode cannot create a red alert from the new temporal rules alone.
"""
from enum import Enum
from .fall_event_memory import FallEventMemory


class FallState(str, Enum):
    NORMAL = 'NORMAL'
    SUSPECTED = 'SUSPECTED'
    TRACK_LOST = 'TRACK_LOST'
    VERIFYING = 'VERIFYING'
    FALL_CONFIRMED = 'FALL_CONFIRMED'
    ALERT_LATCHED = 'ALERT_LATCHED'
    UNKNOWN = 'UNKNOWN'


class FallStateMachine:
    def __init__(self, threshold=.85, window=3.0, enable_temporal=False):
        if not 0 <= threshold <= 1 or window <= 0:
            raise ValueError('invalid configuration')
        self.threshold = threshold
        self.memory = FallEventMemory(window=window)
        self.enable_temporal = enable_temporal
        self.state = FallState.UNKNOWN
        self.latched = False
        self.unresolved = False

    def update(self, now, *, observed, motion=False, down=None, score=None,
               legacy_confirmed=False, legacy_motion_eligible=False,
               legacy_veto=False, safe_verified=False):
        """All affirmative inputs must be derived from fresh real observations.
        legacy_motion_eligible must include ALL old non-score conditions, including
        sleep/slow descent exclusions; do NOT map it to score or box aspect.
        safe_verified requires independently verified safe posture/motion.
        Returns (state, new_alarm); dispatch the alarm only on new_alarm=True.
        """
        self.memory.advance(now)
        if self.latched:
            self.state = FallState.ALERT_LATCHED
            return self.state, False
        if not observed:
            self.memory.record(now, observed=False)
            self.state = FallState.TRACK_LOST
            return self.state, False
        if legacy_veto:
            # Veto invalidates the candidate, not a previously latched alarm.
            self.memory.clear()
        else:
            self.memory.record(now, motion=motion, score=score, down=down)
            if motion:
                self.unresolved = True
        temporal_confirmed = (self.enable_temporal and legacy_motion_eligible
                              and self.memory.ready(now, self.threshold))
        if not legacy_veto and (legacy_confirmed or temporal_confirmed):
            self.latched = True
            self.state = FallState.FALL_CONFIRMED
            return self.state, True
        if self.memory.started is not None:
            self.state = FallState.VERIFYING if down is True else FallState.SUSPECTED
        elif safe_verified:
            self.unresolved = False
            self.state = FallState.NORMAL
        else:
            self.state = FallState.UNKNOWN
        return self.state, False

    def acknowledge(self):
        """Explicit authorized acknowledgment; persist event externally first."""
        self.latched = self.unresolved = False
        self.memory.clear()
        self.state = FallState.UNKNOWN
