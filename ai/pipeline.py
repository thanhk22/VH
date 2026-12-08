"""Camera-worker adapter for the single-person Windows T64 decision rule."""
import os
import time
from types import SimpleNamespace

import cv2

from .bytetrack.byte_tracker_full import BYTETracker
from .integrity import verify_weights
from .t64.decision import CameraTest
from .t64.inference import FallClassifier, Vision, thresholds


class Pipeline:
    def __init__(self, threads=2):
        verify_weights()
        cv2.setNumThreads(1)
        self.vision = Vision(threads)
        self.classifier = FallClassifier(threads)
        self.default_threshold = thresholds()["best-f1"]
        self.trace = os.getenv("VH_TRACE_TRACKS") == "1"
        self.reset()

    def reset(self):
        # Weaker observations may support an existing track.
        self.tracker = BYTETracker(SimpleNamespace(
            track_thresh=0.34, track_buffer=30, match_thresh=0.8, mot20=False))
        self.tracker.det_thresh = 0.45
        self.last_trace = {}
        self.runners = {}
        self.state = "Chờ người"

    def process(self, frame, threshold, timestamp=None):
        now = time.monotonic() if timestamp is None else timestamp
        rows = self.vision.detections(frame)
        tracks = self.tracker.update(rows.copy(), frame.shape[:2], frame.shape[:2])
        visible = {int(track.track_id) for track in tracks}
        for tid in self.runners.keys() - visible:
            runner = self.runners[tid]
            if self.trace and self.last_trace.get(tid) != "lost":
                print(f"VH_TRACK id={tid} lost detections={len(rows)} frames={len(runner.frames)}", flush=True)
                self.last_trace[tid] = "lost"
            runner.miss("Mất dấu")
            if runner.last_seen is None or now - runner.last_seen > 1:
                del self.runners[tid]
                self.last_trace.pop(tid, None)

        result = []
        for track in tracks:
            tid = int(track.track_id)
            if tid not in self.runners:
                self.runners[tid] = CameraTest(self.vision, self.classifier, threshold)
            runner = self.runners[tid]
            runner.threshold = threshold
            box = track.observed_box
            previous = len(runner.frames)
            gap = now - runner.last_seen if runner.last_seen is not None else 0
            label, score, pose = runner.step(frame, now, box)
            if self.trace:
                state = (label, runner.motion.reason)
                if state != self.last_trace.get(tid) or len(runner.frames) < previous:
                    print(f"VH_TRACK id={tid} det={track.score:.2f} gap={gap:.2f}s "
                          f"frames={previous}->{len(runner.frames)} label={label} "
                          f"p={score} reason={runner.motion.reason}", flush=True)
                    self.last_trace[tid] = state
            result.append(dict(id=tid, box=box.tolist(), label=label,
                               points=pose.tolist() if pose is not None else [],
                               abnormal=score, confidence=score, reason=runner.motion.reason))
        self.state = "Đang theo dõi" if tracks else "Chờ người"
        return result
