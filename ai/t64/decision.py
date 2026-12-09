"""T64 decision adapter: real pose observations and conservative event memory."""
from collections import deque
import os
import numpy as np
from .motion_filter import MotionFilter
from .fall_state_machine import FallState, FallStateMachine
from .endpoint_recovery import EndpointRecovery
from .temporal_filter import TemporalFilter
from .temporal_v7 import TemporalV7, POST_GAP
from .temporal_v8 import TemporalV8, EVIDENCE_GAP
from .temporal_v9 import TemporalV9

WINDOW = 64
MIN_OBS = 5  # Existing deployed warmup. window_features resamples to T64.
MAX_TRACK_GAP = 1.0
CONTINUITY_GAP = 2.5
CONTINUITY_WINDOW = 10.0


def overlap(a, b):
    size = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    area = np.prod(size)
    union = np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - area
    return area / max(union, 1)


class CameraTest:
    def __init__(self, vision, classifier, threshold, *, sparse_mode=False):
        self.vision, self.classifier, self.threshold = vision, classifier, threshold
        self.sparse_mode = sparse_mode
        self.frames = deque(maxlen=WINDOW)
        self.times = deque(maxlen=WINDOW)
        self.clear()

    def clear(self):
        self.frames.clear()
        self.times.clear()
        self.event_score = None
        self.event_clip_enabled = os.getenv("VH_EVENT_CLIP", "1") == "1"
        self.motion = MotionFilter(temporal_scores=os.getenv("VH_TEMPORAL_SCORES", "1") == "1", sparse_mode=self.sparse_mode)
        # FSM cannot bypass the geometric motion filter.
        self.event = FallStateMachine(self.threshold)
        self.last_box = self.last_seen = None
        self.alert_score = None
        self.last_score = None
        self.safe_since = None
        self.last_miss = None
        self.gap_upright = False
        self.gap_uncertain = False
        self.motion_threshold = self.threshold
        mode = os.getenv("VH_ENDPOINT_RECOVERY", "off").lower()
        self.endpoint_mode = mode if self.sparse_mode and mode in ("review", "trial") else "off"
        self.endpoint = EndpointRecovery()
        mode = os.getenv("VH_FALL_FILTER", "legacy").lower()
        self.temporal_mode = mode if mode in ("review", "trial") else "legacy"
        self.v7 = os.getenv("VH_FILTER_V7", "0") == "1" and self.temporal_mode != "legacy"
        self.v8 = os.getenv("VH_FILTER_V8", "0") == "1" and self.temporal_mode != "legacy"
        self.v9 = os.getenv("VH_FILTER_V9", "0") == "1" and self.temporal_mode == "trial"
        self.v8 = self.v8 and not self.v9
        self.v7 = self.v7 or self.v8 or self.v9
        self.temporal = (TemporalV9() if self.v9 else TemporalV8(geometry=os.getenv("VH_V8_GEOMETRY", "0") == "1")
                         if self.v8 else TemporalV7() if self.v7 else TemporalFilter())
        self.continuity = self.v9 and self.sparse_mode and os.getenv("VH_TRACK_CONTINUITY", "0") == "1"
        self.fast_clip = os.getenv("VH_FAST_POSE", "0") == "1" and self.temporal_mode != "legacy"

    def miss(self, reason, now=None, *, pose_gap=False):
        if self.motion.tilt is not None and self.motion.tilt < 50:
            self.gap_upright = True
        self.motion.pause()
        self.endpoint.clear()
        if self.v7:
            self.temporal.miss(now, pose_gap=pose_gap)
        else:
            self.temporal.miss(now)
        if self.temporal_mode != "legacy" and os.getenv("VH_TRACE_FILTER") == "1":
            print(f"VH_FILTER mode={self.temporal_mode} t={now} status=THIEU DU LIEU reason={reason}", flush=True)
        self.safe_since = None
        self.last_miss = now
        self.motion.reason = reason
        if now is not None and (self.event.memory.last_time is None or now > self.event.memory.last_time):
            self.event.update(now, observed=False)
        if self.event.latched:
            return "FALL", self.alert_score, None
        return reason, None, None

    def step(self, image, now, box, *, matched_hint=False, pose_override=None, classify=True, continuity_verified=False):
        gap = now-self.last_seen if self.last_seen is not None else 0.
        # A real, unique, same-track detection with strong overlap can retain
        # classifier samples. A missing interval is not observed motion.
        bridge = bool(self.continuity and continuity_verified and classify
                      and pose_override is None and self.last_box is not None
                      and MAX_TRACK_GAP < gap <= CONTINUITY_GAP
                      and overlap(self.last_box, box) >= .35)
        if bridge:
            self.motion.pause()
            self.temporal.miss(now-1e-6, pose_gap=True)
            self.gap_uncertain = True
            if os.getenv("VH_TRACE_FILTER") == "1":
                print(f"VH_CONTINUITY keep gap={gap:.3f}s frames={len(self.frames)} reason=same_track_overlap", flush=True)
        if self.v9 and self.temporal.needs_link:
            linked = (self.last_seen is not None and 0 < now-self.last_seen <= EVIDENCE_GAP
                      and (matched_hint or overlap(self.last_box, box) >= .35))
            if not linked:
                self.clear()
                self.temporal.uncertain = True
            else:
                self.temporal.relink(True)
        if self.last_seen is not None and (now <= self.last_seen or now - self.last_seen > MAX_TRACK_GAP) and not bridge:
            # A long observation gap invalidates classifier/motion history, but
            # is not proof that the existing person recovered. Keep only the
            # uncertainty marker; no positive evidence is carried over.
            uncertain = (now > self.last_seen and (self.gap_upright or self.gap_uncertain
                          or self.temporal.candidate or self.temporal.uncertain
                          or self.event.unresolved or self.event.latched
                          or (self.motion.tilt is not None and self.motion.tilt < 50)))
            # V7: reset old classifier history, but retain an observed event
            # only across a bounded gap and a locally verified association.
            keep = (self.v7 and 0 < now-self.last_seen <= (EVIDENCE_GAP if self.v8 or self.v9 else POST_GAP)
                    and (matched_hint or overlap(self.last_box, box) >= .35)
                    and (self.temporal.candidate or self.temporal.confirmed
                         or ((self.v8 or self.v9) and self.temporal.baseline is not None and now-self.temporal.baseline.t <= (EVIDENCE_GAP if self.v9 else 1.25))))
            temporal, event, alert = self.temporal, self.event, self.alert_score
            self.clear()
            if keep:
                self.temporal = temporal
                self.temporal.miss(now-1e-6, pose_gap=self.v8 or self.v9)
                if event.latched:
                    self.event, self.alert_score = event, alert
            self.gap_uncertain = uncertain
            self.temporal.uncertain = uncertain
        if self.last_box is not None and overlap(self.last_box, box) < 0.08 and not matched_hint:
            old = self.last_box
            shift = np.linalg.norm((old[:2] + old[2:] - box[:2] - box[2:]) / 2)
            scale = min(np.linalg.norm(old[2:] - old[:2]), np.linalg.norm(box[2:] - box[:2]))
            if now - self.last_seen > 0.50 or shift > 0.70 * scale:
                uncertain = (self.v8 or self.v9) and (self.temporal.baseline is not None or self.temporal.candidate or self.temporal.uncertain or self.temporal.confirmed)
                self.clear()
                if uncertain:
                    self.temporal.uncertain = True
                    self.gap_uncertain = True
        verified_pose_gap = bool(self.v7 and self.last_box is not None and self.last_seen is not None
                                 and 0 < now-self.last_seen <= 1.0
                                 and (matched_hint or overlap(self.last_box, box) >= .35))
        pose = np.asarray(self.vision.keypoints(image, box) if pose_override is None else pose_override)
        if pose.shape != (17, 3) or not np.isfinite(pose).all():
            return self.miss("THIEU DU LIEU", now, pose_gap=verified_pose_gap)
        visible = pose[:, 2] >= 0.25
        if visible.sum() < 8 or visible[11:13].sum() == 0:
            if os.getenv("VH_TRACE_FILTER") == "1":
                print(f"VH_POSE t={now:.3f} visible={visible.sum()}/17 hips={visible[11:13].sum()}/2 "
                      f"torso_conf={pose[[5,6,11,12],2].round(3).tolist()} frames={len(self.frames)}", flush=True)
            return self.miss("Khung xuong chua ro - lui lai", now, pose_gap=verified_pose_gap)
        if (self.sparse_mode and self.last_seen is not None
                and now - self.last_seen > .35 and self.motion.tilt is not None
                and self.motion.tilt < 50):
            self.gap_upright = True
        # Keep existing preprocessing but never combine skeletons across a long gap.
        if self.continuity:
            # Do not classify a very old, sparsely sampled history forever.
            while self.times and now-self.times[0] > CONTINUITY_WINDOW:
                self.times.popleft()
                self.frames.popleft()
        self.frames.append(pose.copy())
        self.times.append(now)
        self.last_box, self.last_seen = np.asarray(box).copy(), now
        ready = len(self.frames) >= MIN_OBS and self.classifier is not None
        score = self.classifier.probability(self.frames) if ready and classify else None
        self.last_score = score
        self.event_score = None
        # The long sliding window can dilute a rapid transition among many
        # upright poses. Score a second, real event-local clip only after
        # the existing geometry filter has witnessed a drop. Never create
        # extra poses or lower the configured threshold. Require a minimum
        # time span and real observations; same T64 preprocessor as before.
        anchor = self.motion.anchor
        anchor_time = anchor.time if anchor is not None else None
        started = self.motion.triggered
        if self.temporal_mode != "legacy" and self.temporal.candidate:
            anchor_time, started = self.temporal.anchor.t, self.temporal.started
        if self.v7 and not self.temporal.confirmed:
            early_anchor = self.temporal.clip_anchor(now, pose, box)
            if early_anchor is not None and not self.temporal.candidate:
                anchor_time, started = early_anchor, now
        if (self.event_clip_enabled and ready and not self.event.latched
                and anchor_time is not None and started is not None
                and now - started <= (8.0 if self.temporal_mode != "legacy" else 3.0)
                and self.last_seen is not None
                and (self.temporal_mode != "legacy" or (self.motion.last_sample is not None and now - self.motion.last_sample <= 0.80))
                and score is not None and score < self.threshold):
            local = [(t, p) for t, p in zip(self.times, self.frames)
                     if t >= anchor_time - (0.75 if self.v7 else 0.35)]
            if ((5 if self.fast_clip else 6) <= len(local) < len(self.frames)
                    and local[-1][0] - local[0][0] >= 0.40
                    and local[0][0] <= anchor_time
                    and all(0 < b[0]-a[0] <= (0.80 if self.sparse_mode else 0.50) for a,b in zip(local, local[1:]))):
                self.event_score = self.classifier.probability([p for _,p in local])
                if self.fast_clip and os.getenv("VH_TRACE_FILTER") == "1":
                    print(f"VH_CLIP n={len(local)} span={local[-1][0]-local[0][0]:.3f}s "
                          f"full={score:.4f} local={self.event_score:.4f}", flush=True)
        effective_score = max((v for v in (score, self.event_score) if v is not None), default=None)
        if self.threshold != self.motion_threshold:
            self.motion.high_hits.clear()
            self.motion.high_since = None
            self.event.memory.clear()
            self.endpoint.clear()
            if not self.temporal.confirmed:
                self.temporal.clear()
            self.motion_threshold = self.threshold
        self.event.threshold = self.threshold
        high = effective_score is not None and effective_score >= self.threshold
        alarm = self.motion.update(now, pose, box, high)  # V9: scheduling/diagnostics only, never veto
        if self.temporal_mode != "legacy":
            temporal_ready = (self.temporal.update(now, pose, box, effective_score, self.threshold, detector=pose_override is None)
                              if self.v8 or self.v9 else self.temporal.update(now, pose, box, effective_score, self.threshold))
            if os.getenv("VH_TRACE_FILTER") == "1":
                print(f"VH_FILTER mode={self.temporal_mode} v7={int(self.v7)} v8={int(self.v8)} v9={int(self.v9)} t={now:.3f} score={effective_score} "
                      f"status={self.temporal.status} reason={self.temporal.reason}", flush=True)
            if self.temporal_mode == "trial":
                # The new rule is the sole confirmation gate in trial; no legacy
                # anchor/angle/FSM veto. Never publish from unscored replay.
                self.motion.reason = self.temporal.reason
                if temporal_ready and classify:
                    if effective_score is not None and effective_score >= self.threshold:
                        self.alert_score = max(self.alert_score or 0., effective_score)
                    self.event.update(now, observed=True, legacy_confirmed=True, score=effective_score)
                elif self.event.latched and self.temporal.recovered:
                    self.event.acknowledge()
                    self.alert_score = None
                if self.event.latched:
                    return "FALL", self.alert_score, pose
                if self.v9:
                    return self.temporal.status, effective_score, pose
                if self.temporal.candidate or self.temporal.status == "THIEU DU LIEU":
                    return self.temporal.status, effective_score, pose
                if not ready:
                    return "Đang theo dõi", None, pose
                return "NORMAL", effective_score, pose
        endpoint_ready = False
        if self.endpoint_mode != "off" and not self.event.latched:
            # Only actual pose observations, never flow coordinates or a stale box.
            # Replay poses may contribute geometry, but only scored observations
            # can contribute model evidence. miss()/clear() invalidate the candidate.
            endpoint_ready = self.endpoint.update(now, pose, box, effective_score, self.threshold)
            if os.getenv("VH_TRACE_ENDPOINT") == "1":
                print(f"VH_ENDPOINT t={now:.3f} score={effective_score} mode={self.endpoint_mode} "
                      f"ready={endpoint_ready} reason={self.endpoint.reason}", flush=True)
        endpoint_alarm = (endpoint_ready and self.endpoint_mode == "trial" and classify
                          and alarm is not None and self.motion.anchor is None)
        if endpoint_alarm:
            self.motion.reason = "Nga theo hai dau mut; nhanh + nam + hai diem Fall cao (thu nghiem)"
        motion = self.motion.anchor is not None
        down = self.motion.low_since is not None if alarm is not None else None
        if alarm or endpoint_alarm:
            candidates = [v for v in (self.alert_score, effective_score, self.event.memory.peak_score) if v is not None]
            self.alert_score = max(candidates, default=None)
        # Confirmed events survive missing/low-scoring frames. Re-arm only after
        # a real upright posture, continuously observed, with no active drop.
        upright = alarm is False and not motion and self.motion.tilt is not None and self.motion.tilt < 50
        if upright:
            if self.safe_since is None:
                self.safe_since = now
        else:
            self.safe_since = None
        safe = self.safe_since is not None and now - self.safe_since >= 0.45
        if self.gap_upright and self.motion.tilt is not None and self.motion.tilt >= 55:
            self.gap_uncertain = True
        if safe:
            self.gap_upright = self.gap_uncertain = False
        if self.event.latched and safe:
            self.event.acknowledge()  # internal re-arm only; DB acknowledgment is separate
            self.alert_score = None
        state, _ = self.event.update(now, observed=alarm is not None, motion=motion,
                                     down=down, score=effective_score, legacy_confirmed=bool(alarm) or endpoint_alarm,
                                     safe_verified=safe)
        if self.event.latched:
            if self.alert_score is None:
                self.alert_score = effective_score
            return "FALL", self.alert_score, pose
        if alarm is None:
            return "THIEU DU LIEU", score, pose
        if self.endpoint_mode != "off" and self.endpoint.candidate and alarm is not None:
            self.motion.reason = self.endpoint.reason
            return "NGHI NGO NGA - KIEM TRA", effective_score, pose
        if self.gap_uncertain and not motion:
            self.motion.reason = "Thieu quan sat chuyen tu the; can kiem tra truc tiep"
            return "THIEU DU LIEU", score, pose
        if self.sparse_mode and self.event.unresolved and not motion:
            self.motion.reason = "Het cua so xac minh; can kiem tra truc tiep"
            return "THIEU DU LIEU", effective_score, pose
        if state in (FallState.SUSPECTED, FallState.VERIFYING) or self.event.unresolved:
            return "CHUA XAC NHAN", effective_score, pose
        if not ready:
            return "Đang theo dõi", None, pose
        if high:
            if self.sparse_mode and not motion and not self.gap_uncertain and len(self.motion.history) >= 2:
                self.motion.reason = "Diem cao nhung khong co su kien ha nhanh; khong xac nhan nga"
                return "NORMAL", effective_score, pose
            return "CHUA XAC NHAN", effective_score, pose
        return "NORMAL", score, pose
