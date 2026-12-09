"""Thread-safe bounded capture-frame buffer. No camera ownership or AI thread."""
from collections import deque
from threading import Lock
from math import isfinite


class FrameBuffer:
    def __init__(self, seconds=3., max_frames=45, max_bytes=48*1024*1024):
        if seconds <= 0 or max_frames < 1 or max_bytes < 1:
            raise ValueError('invalid buffer bounds')
        self.seconds, self.max_frames, self.max_bytes = seconds, max_frames, max_bytes
        self._frames, self._bytes = deque(), 0
        self._lock = Lock()

    def append(self, timestamp, frame):
        if not isfinite(timestamp) or frame.nbytes > self.max_bytes:
            raise ValueError('invalid timestamp or oversized frame')
        with self._lock:
            if self._frames and timestamp <= self._frames[-1][0]:
                raise ValueError('timestamps must increase')
            owned = frame.copy()
            owned.setflags(write=False)
            self._frames.append((timestamp, owned))
            self._bytes += owned.nbytes
            while (len(self._frames) > self.max_frames or self._bytes > self.max_bytes
                   or timestamp-self._frames[0][0] > self.seconds):
                self._bytes -= self._frames.popleft()[1].nbytes

    def snapshot(self, start=None, end=None):
        """Read-only frames, ordered by capture timestamp; copy before drawing."""
        with self._lock:
            return [(t,f) for t,f in self._frames if (start is None or t>=start)
                    and (end is None or t<=end)]

    def fps(self, now, window=2.):
        """Recent real capture rate; 0 means insufficient or stale samples."""
        with self._lock:
            times = [t for t, _ in self._frames if now-window <= t <= now]
        if len(times) < 2 or now-times[-1] > 1.5:
            return 0.
        return round((len(times)-1)/(times[-1]-times[0]), 1)

    def clear(self):
        with self._lock:
            self._frames.clear()
            self._bytes = 0
