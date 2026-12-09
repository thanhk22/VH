"""T64 pipeline with bounded replay of real capture frames and optical ROI hints."""
import os
import time
from types import SimpleNamespace
import cv2
import numpy as np
from .bytetrack.byte_tracker_full import BYTETracker
from .integrity import verify_weights
from .t64.decision import CameraTest, overlap
from .t64.inference import FallClassifier, Vision, thresholds
from .t64.optical_tracker import OpticalTracker
from .t64.low_fps import usable_pose, stable_box
from .t64.fast_pose import valid_roi_pose, DETECT_INTERVAL, MAX_PENDING, MIN_POSE_INTERVAL


class Pipeline:
    def __init__(self, threads=2):
        verify_weights()
        cv2.setNumThreads(1)
        self.vision = Vision(threads)
        self.classifier = FallClassifier(threads)
        self.default_threshold = thresholds()["best-f1"]
        self.trace = os.getenv("VH_TRACE_TRACKS") == "1"
        self.replay_enabled = os.getenv("VH_REPLAY", "1") == "1"
        self.roi_enabled = os.getenv("VH_ROI_REDETECT", "1") == "1"
        self.low_fps = os.getenv("VH_LOW_FPS", "1") == "1"
        self.fast_pose = self.low_fps and os.getenv("VH_FAST_POSE", "0") == "1"
        self.fast_full_replay = os.getenv("VH_FULL_REPLAY", "0") == "1"
        self.reset()

    def reset(self):
        self.tracker = BYTETracker(SimpleNamespace(
            track_thresh=0.34, track_buffer=30, match_thresh=0.8, mot20=False))
        self.tracker.det_thresh = 0.45
        self.last_trace = {}
        self.runners = {}
        self.flow = OpticalTracker(max_age=1.45 if self.low_fps else .75)
        self.flow_id = None
        self.flow_time = None
        self.last_capture = None
        self.last_detection = None
        self.provisional = None
        self.fast_pending = []
        self.fast_pending_frames = {}
        self.fast_urgent = False
        self.fast_committed = self.fast_discarded = 0
        self.flow_samples = []
        self.det_count = self.pose_only_count = self.pose_replay_count = 0
        self.det_ms = 0.
        self.capture_gap = None
        self.last_replay = float('-inf')
        self.replay_count = 0
        self.roi_count = 0
        self.last_roi = float("-inf")
        self.pending_falls = []
        self.state = "Chờ người"

    def _reset_flow(self):
        self.flow.reset()
        self.flow_id = self.flow_time = None
        self.provisional = None
        self.fast_discarded += len(self.fast_pending)
        self.fast_pending = []
        self.fast_pending_frames = {}
        self.fast_urgent = False

    def _flow_to(self, frame, now, history):
        if self.flow_id is None or self.flow_time is None or self.flow.gray is None:
            return None
        if len(self.runners) != 1:
            self._reset_flow()
            return None
        samples = [(t, f) for t, f in history if self.flow_time < t < now]
        # Flow age is bounded; at most 30 small LK steps per capture.
        estimate = None
        for t, f in samples[-30:] + [(now, frame)]:
            if t <= self.flow_time:
                continue
            estimate = self.flow.update(f, t)
            self.flow_time = t
            if estimate is None:
                self._reset_flow()
                self.flow_samples = []
                return None
            if t < now:
                self.flow_samples.append((t, f, estimate))
        return estimate

    def _eligible_replay(self, rows, now, history):
        if (not self.replay_enabled or len(self.runners) != 1 or self.last_capture is None
                or not .22 <= now - self.last_capture <= .80
                or now - self.last_replay < .70 or len(rows) > 1):
            return None
        runner = next(iter(self.runners.values()))
        if runner.last_box is None or runner.last_seen is None or now - runner.last_seen > .80:
            return None
        old = runner.last_box
        # Only replay when an existing observed person has a missed/changed box
        # or an ongoing witnessed descent; do not slow the ordinary pipeline.
        changed = not len(rows) or runner.motion.anchor is not None
        if len(rows):
            box = rows[0, :4]
            delta = np.linalg.norm((box[:2]+box[2:] - old[:2]-old[2:])/2)
            scale = max(1., np.linalg.norm(old[2:] - old[:2]))
            changed |= overlap(old, box) < .60 or delta / scale > .10
        if not changed:
            return None
        choices = [(t,f) for t,f in history if self.last_capture+.08 <= t <= now-.08]
        if not choices:
            return None
        return min(choices, key=lambda item: abs(item[0] - (self.last_capture+now)/2))

    def process(self, frame, threshold, timestamp=None, *, history=()):
        now = time.monotonic() if timestamp is None else timestamp
        start = time.monotonic()
        self.pending_falls = []
        if self.last_capture is not None and now <= self.last_capture:
            self.reset()
        self.capture_gap = None if self.last_capture is None else now-self.last_capture
        self.flow_samples = []
        # At low cadence, skip at most one detector on a stable, single track.
        # A pose sampled in that slot stays provisional until real detection
        # validates identity. Never dispatch a fall from a predicted box.
        estimate = self._flow_to(frame, now, history) if self.low_fps else None
        runner = self.runners.get(self.flow_id)
        if self.fast_pose:
            # A short burst of real poses on a reliable ROI, then a genuine
            # detector refresh. No alarm/track history mutation before validation.
            previous = self.fast_pending[-1] if self.fast_pending else None
            since = now-self.last_detection if self.last_detection is not None else float('inf')
            last = previous[1] if previous else runner.last_seen if runner is not None else None
            reason = 'suspected_descent' if self.fast_urgent else 'detector_due'
            if (not self.fast_urgent and estimate is not None and runner is not None and len(self.runners) == 1
                    and 0 < since < DETECT_INTERVAL and len(self.fast_pending) < MAX_PENDING
                    and last is not None and MIN_POSE_INTERVAL <= now-last <= .80):
                box = np.asarray(estimate.box)
                pose = self.vision.keypoints(frame, box)
                ref = ((previous[1], previous[2], previous[3]) if previous else
                       (runner.last_seen, runner.last_box, runner.frames[-1]) if runner.frames else None)
                if valid_roi_pose(now, pose, box, ref):
                    self.fast_pending.append((self.flow_id, now, box.copy(), pose.copy()))
                    self.fast_pending_frames[now] = frame.copy()
                    self.pose_only_count += 1
                    if (getattr(runner, 'v7', False) and not runner.temporal.candidate
                            and not runner.temporal.confirmed
                            and runner.temporal.clip_anchor(now, pose, box) is not None):
                        # Request the next real detector observation immediately;
                        # this is scheduling only, never a fall confirmation.
                        self.fast_urgent = True
                        if self.trace:
                            print('VH_FAST urgent=1 reason=rapid_pose_change', flush=True)
                    self.last_capture = now
                    self.state = "Pose ROI; cho detection kiem tra"
                    if self.trace:
                        print(f"VH_FAST mode=pose pending={len(self.fast_pending)} det_calls={self.det_count} "
                              f"pose_only={self.pose_only_count} latency={time.monotonic()-start:.3f}s", flush=True)
                    return [dict(id=self.flow_id, box=box.tolist(), label="FALL" if runner.event.latched else
                                 "CHUA XAC NHAN" if runner.temporal.candidate or ((getattr(runner, "v8", False) or getattr(runner, "v9", False)) and self.fast_urgent) else
                                 runner.temporal.status if (getattr(runner, "v8", False) or getattr(runner, "v9", False)) and runner.last_score is not None and runner.temporal.status != "FALL" else "Đang theo dõi",
                                 points=pose.tolist(), predicted=True, box_source="flow_pose",
                                 abnormal=runner.alert_score if runner.event.latched else None, confidence=None,
                                 model_probability=None, event_probability=None,
                                 reason="Pose that; cho detector xac minh ID")]
                reason = 'roi_pose_invalid'
            elif estimate is None:
                reason = 'flow_unavailable'
            elif runner is None or len(self.runners) != 1:
                reason = 'no_single_track'
            if self.trace:
                print(f"VH_FAST mode=detect reason={reason} pending={len(self.fast_pending)} "
                      f"since_det={since:.3f} committed={self.fast_committed} discarded={self.fast_discarded}", flush=True)
        if (not self.fast_pose and self.low_fps and estimate is not None and runner is not None
                and self.provisional is None and self.last_detection is not None
                and .30 <= now-self.last_detection <= .80 and runner.last_seen is not None
                and now-runner.last_seen <= .80 and runner.motion.anchor is None
                and not runner.event.latched and not runner.event.unresolved
                and runner.motion.tilt is not None and runner.motion.tilt < 50
                and stable_box(runner.last_box, estimate.box)):
            box = np.asarray(estimate.box)
            pose = self.vision.keypoints(frame, box)
            if usable_pose(pose, box, runner.frames[-1] if runner.frames else None):
                self.provisional = (self.flow_id, now, box, pose.copy())
                self.pose_only_count += 1
                self.last_capture = now
                self.state = "Pose ROI; cho detection kiem tra"
                if self.trace:
                    print(f"VH_PERF mode=pose_only latency={time.monotonic()-start:.3f}s det={self.det_count} pose_only={self.pose_only_count}", flush=True)
                return [dict(id=self.flow_id, box=box.tolist(), label="Đang theo dõi",
                             points=pose.tolist(), predicted=True, box_source="flow_pose",
                             abnormal=None, confidence=None, model_probability=None,
                             event_probability=None, reason="Pose that; cho detector xac minh ID")]
        self.fast_urgent = False
        det_start = time.monotonic()
        rows = self.vision.detections(frame)
        self.det_ms = 1000*(time.monotonic()-det_start)
        self.det_count += 1
        self.last_detection = now
        replay = self._eligible_replay(rows, now, history) if (not self.low_fps or self.fast_full_replay and estimate is None) else None
        if replay is not None:
            t, image = replay
            self.last_replay = now
            replay_rows = self.vision.detections(image)
            self.det_count += 1
            if len(replay_rows) == 1 and replay_rows[0,4] >= .45:
                runner = next(iter(self.runners.values()))
                if overlap(runner.last_box, replay_rows[0,:4]) >= .25:
                    self.replay_count += 1
                    intermediate = self._advance(image, replay_rows, threshold, t, history)
                    self.pending_falls.extend(dict(p, evidence_frame=image, evidence_time=t)
                                              for p in intermediate if p['label'] == 'FALL' and not p['predicted'])
        result = self._advance(frame, rows, threshold, now, history, estimate=estimate,
                               flow_done=self.low_fps and replay is None)
        self.last_capture = now
        if self.trace:
            print(f"VH_PERF latency={time.monotonic()-start:.3f}s replay={self.replay_count} "
                  f"roi={self.roi_count} detections={len(rows)} tracks={len(result)} "
                  f"det_ms={self.det_ms:.1f} det_calls={self.det_count} pose_only={self.pose_only_count} "
                  f"pose_replay={self.pose_replay_count} capture_gap={self.capture_gap} "
                  f"pose_ms={getattr(self.vision, 'pose_ms', 0):.1f} classifier_ms={getattr(self.classifier, 'last_ms', 0):.1f}", flush=True)
        return result

    def _roi_redetect(self, frame, now, estimate):
        # Bounded fallback: detector on a larger crop around a validated flow
        # estimate. Unlike a synthetic box, a candidate must be a new genuine
        # YOLOX detection in this very frame. Never use across multiple people.
        if (not self.roi_enabled or estimate is None or len(self.runners) != 1
                or now - self.last_roi < .35):
            return None
        self.last_roi = now
        box = np.asarray(estimate.box, dtype=float)
        w,h = box[2:] - box[:2]
        ih,iw = frame.shape[:2]
        x1,y1 = np.maximum(0, np.floor(box[:2] - [.4*w,.4*h])).astype(int)
        x2,y2 = np.minimum([iw,ih], np.ceil(box[2:] + [.4*w,.4*h])).astype(int)
        if x2-x1 < 32 or y2-y1 < 32 or (x2-x1)*(y2-y1) > .85*iw*ih:
            return None
        self.roi_count += 1
        found = self.vision.detections(frame[y1:y2,x1:x2]).copy()
        if len(found) != 1 or found[0,4] < .45:
            return None
        found[0,:4] += [x1,y1,x1,y1]
        if overlap(found[0,:4], box) < .35:
            return None
        return found

    def _advance(self, frame, rows, threshold, now, history, *, estimate=None, flow_done=False):
        if not flow_done:
            estimate = self._flow_to(frame, now, history)
        # Do not override any full-frame detections or invent observations.
        if not len(rows) and (not self.low_fps or now-self.last_roi >= 2.0):
            recovered = self._roi_redetect(frame, now, estimate)
            if recovered is not None:
                rows = recovered
        hint = None
        if estimate is not None and len(rows) == 1 and rows[0,4] >= .45:
            if overlap(np.asarray(estimate.box), rows[0,:4]) >= .35:
                hint = (self.flow_id, np.asarray(estimate.box))
        tracks = self.tracker.update(rows.copy(), frame.shape[:2], frame.shape[:2], flow_hint=hint)
        visible = {int(track.track_id) for track in tracks}
        result = []
        for tid in list(self.runners.keys() - visible):
            runner = self.runners[tid]
            label, score, _ = runner.miss("Mất dấu", now)
            if self.trace and self.last_trace.get(tid) != "lost":
                print(f"VH_TRACK id={tid} lost detections={len(rows)} frames={len(runner.frames)}", flush=True)
                self.last_trace[tid] = "lost"
            if not len(rows) and not tracks and len(self.runners) == 1:
                # If flow is unavailable, show a clearly stale last observation
                # for at most 0.5s, never use it for pose or red alert.
                display = (list(estimate.box) if estimate is not None and tid == self.flow_id else None)
                source = "optical_flow"
                if display is None and runner.last_seen is not None and now - runner.last_seen <= .5:
                    display = runner.last_box.tolist()
                    source = "last_seen"
                if display is not None:
                    result.append(dict(id=tid, box=display, label=label, points=[],
                                       abnormal=score, confidence=score, predicted=True,
                                       box_source=source, model_probability=None, event_probability=None,
                                       reason="Mất detection; khung không phải quan sát hiện tại"))
            if runner.last_seen is None or now - runner.last_seen > 3:
                del self.runners[tid]
                self.last_trace.pop(tid, None)
                if tid == self.flow_id:
                    self._reset_flow()
        provisional, self.provisional = self.provisional, None
        batch, self.fast_pending = self.fast_pending, []
        batch_frames, self.fast_pending_frames = self.fast_pending_frames, {}
        if batch:
            # Require a real single-person detector observation and the same
            # ByteTrack ID; ambiguous/missing association discards entire batch.
            if (hint is None or len(tracks) != 1 or len(rows) != 1
                    or int(tracks[0].track_id) != hint[0]
                    or any(x[0] != hint[0] for x in batch)):
                self.fast_discarded += len(batch)
                batch = []
        for track in tracks:
            tid = int(track.track_id)
            if tid not in self.runners:
                self.runners[tid] = CameraTest(self.vision, self.classifier, threshold, sparse_mode=self.low_fps)
            runner = self.runners[tid]
            runner.threshold = threshold
            box = track.observed_box
            if batch and hint is not None and hint[0] == tid:
                valid = (runner.last_seen is not None and all(
                    0 < b-a <= .80 for a,b in zip(
                        [runner.last_seen]+[x[1] for x in batch],
                        [x[1] for x in batch]+[now])))
                if valid:
                    for _, pt, pb, pp in batch:
                        # Only now do the real poses enter the classifier/filter.
                        # Never dispatch directly from a provisional ROI.
                        label, score, _ = runner.step(None, pt, pb, matched_hint=True, pose_override=pp)
                        if getattr(runner, 'v7', False) and label == 'FALL' and runner.event.latched:
                            # Identity has just been verified by the detector;
                            # retain a confirmed event even if the current pose fails.
                            self.pending_falls.append(dict(id=tid, label='FALL', abnormal=score, confidence=score,
                                                           predicted=False, box=pb.tolist(),
                                                           evidence_frame=batch_frames.get(pt), evidence_time=pt))
                        self.fast_committed += 1
                else:
                    self.fast_discarded += len(batch)
            if self.low_fps and hint is not None and hint[0] == tid and runner.last_seen is not None:
                # Commit a previously computed real pose only after a strong,
                # unambiguous detector/ByteTrack association. A changed ID or
                # failed flow discards it, not transfers it to the new track.
                if (provisional is not None and provisional[0] == tid
                        and runner.last_seen < provisional[1] < now
                        and provisional[1]-runner.last_seen <= .80):
                    _, pt, pb, pp = provisional
                    runner.step(None, pt, pb, matched_hint=True, pose_override=pp, classify=False)
                # One real intermediate pose only on a changed box or suspected
                # event. No YOLOX rerun; select an actual captured frame.
                if (self.replay_enabled and now-runner.last_seen > .35
                        and now-runner.last_seen <= 1.45
                        and (not stable_box(runner.last_box, box) or runner.motion.anchor is not None
                             or (self.fast_pose and runner.temporal.candidate))):
                    choices = [(t,f,e) for t,f,e in self.flow_samples
                               if runner.last_seen+.08 <= t <= now-.08]
                    if choices:
                        t, f, e = min(choices, key=lambda x: abs(x[0]-(runner.last_seen+now)/2))
                        pb = np.asarray(e.box)
                        pp = self.vision.keypoints(f, pb)
                        if usable_pose(pp, pb, runner.frames[-1] if runner.frames else None):
                            runner.step(None, t, pb, matched_hint=True, pose_override=pp, classify=False)
                            self.pose_replay_count += 1
            previous = len(runner.frames)
            gap = now - runner.last_seen if runner.last_seen is not None else 0
            label, score, pose = runner.step(frame, now, box,
                                             matched_hint=hint is not None and hint[0] == tid,
                                             continuity_verified=(len(rows) == len(tracks) == len(self.runners) == 1
                                                                  and track.score >= .45
                                                                  and runner.last_seen is not None))
            if self.trace:
                state = (label, runner.motion.reason)
                if state != self.last_trace.get(tid) or len(runner.frames) < previous or (runner.continuity and gap > 1.):
                    print(f"VH_TRACK id={tid} det={track.score:.2f} gap={gap:.2f}s "
                          f"frames={previous}->{len(runner.frames)} label={label} "
                          f"p={runner.last_score} event_p={runner.event_score} reason={runner.motion.reason}", flush=True)
                    self.last_trace[tid] = state
            if self.low_fps and pose is None and label == "FALL":
                # A latch on prior observations is preserved, but a missing pose
                # on this current detection cannot create a fresh red alert.
                label = "THIEU DU LIEU"
                score = None
            result.append(dict(id=tid, box=box.tolist(), label=label,
                               points=pose.tolist() if pose is not None else [],
                               abnormal=score, confidence=score, predicted=False,
                               model_probability=runner.last_score if pose is not None else None,
                               event_probability=runner.event_score if pose is not None else None,
                               box_source="detection",
                               reason=runner.motion.reason))
        # No transfer of skeleton or evidence between track IDs. Optical hints are
        # restricted to one unambiguous real track; estimates are display-only.
        if len(tracks) == 1 and len(rows) == 1 and len(self.runners) == 1:
            track = tracks[0]
            if track.score >= .45 and self.flow.seed(frame, track.observed_box, now):
                self.flow_id, self.flow_time = int(track.track_id), now
            else:
                self._reset_flow()
        elif len(rows) or tracks or len(self.runners) != 1:
            self._reset_flow()
        self.state = "Đang theo dõi" if tracks else ("Mất dấu tạm thời" if self.runners else "Chờ người")
        return result
