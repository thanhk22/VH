"""Per-person evidence, using monotonic capture timestamps in seconds.
No inference, identity matching or posture classification is performed here.
"""
from dataclasses import dataclass
from math import isfinite


@dataclass
class FallEventMemory:
    window: float = 3.0
    started: float | None = None
    peak_score: float | None = None
    last_time: float | None = None
    down_since: float | None = None
    down_samples: int = 0
    last_down: float | None = None

    def clear(self):
        self.started = self.peak_score = self.down_since = self.last_down = None
        self.down_samples = 0

    def advance(self, now):
        if not isfinite(now) or (self.last_time is not None and now <= self.last_time):
            raise ValueError('capture timestamp must strictly increase')
        self.last_time = now
        if self.started is not None and now - self.started > self.window:
            self.clear()

    def record(self, now, *, motion=False, score=None, down=None,
               observed=True, max_down_gap=0.5):
        """motion = real, validated rapid descent from existing motion gate.
        Call advance(now) first, exactly once per capture observation.
        down=None means unknown; score=None means unavailable.
        """
        if not observed:
            down = None
            motion = False
            score = None
        if motion and self.started is None:
            self.started = now
        if self.started is None:
            return
        if score is not None and isfinite(score) and 0 <= score <= 1:
            self.peak_score = score if self.peak_score is None else max(self.peak_score, score)
        if down is True:
            if self.last_down is None or now - self.last_down > max_down_gap:
                self.down_since, self.down_samples = now, 0
            self.last_down = now
            self.down_samples += 1
        else:
            self.down_since = self.last_down = None
            self.down_samples = 0

    def ready(self, now, threshold, min_down=0.3):
        return (self.started is not None and now - self.started <= self.window
                and self.peak_score is not None and self.peak_score >= threshold
                and self.down_since is not None and self.down_samples >= 2
                and now - self.down_since >= min_down)
