"""Deterministic regressions for the camera's motion confirmation rule."""
import math
import unittest

import numpy as np

from ai.t64.motion_filter import MotionFilter


def example(progress, *, upright=False):
    """Rotate the torso while its hips descend, returning raw image coordinates."""
    angle = 0 if upright else math.radians(82 * progress)
    hips = np.array([250, 220 + 96 * progress])
    shoulders = hips + [80 * math.sin(angle), -80 * math.cos(angle)]
    pose = np.ones((17, 3), np.float32)
    for side, offset in enumerate((-8, 8)):
        pose[5 + side, :2] = shoulders + [offset, 0]
        pose[11 + side, :2] = hips + [offset, 0]
    box = np.array([120, 95 + 145 * progress, 330 + 50 * progress, 405])
    return pose, box


class MotionTests(unittest.TestCase):
    def simulate(self, seconds_to_lower, fps=20, upright=False, high=True, jitter=False):
        detector = MotionFilter()
        alarms = []
        for i in range(round((seconds_to_lower + 2.5) * fps)):
            t = i / fps
            p = np.clip((t - 1) / seconds_to_lower, 0, 1)
            pose, box = example(p, upright=upright)
            if jitter:
                pose[:, :2] += [2 * np.sin(i), 3 * np.cos(i)]
            alarms.append(detector.update(t, pose, box, high))
        return alarms

    def test_slow_lie_with_persistently_high_score(self):
        for fps in (8, 15, 30):
            self.assertFalse(any(self.simulate(4, fps, jitter=True)))

    def test_sit_then_slowly_recline_with_high_score(self):
        gate = MotionFilter()
        for i in range(180):
            t = i / 20
            sit = np.clip((t - 1) / 0.6, 0, 1)
            recline = np.clip((t - 2.0) / 4, 0, 1)
            pose, box = example(recline)
            pose[:, 1] += sit * 80
            box[[1, 3]] += sit * 80
            self.assertFalse(gate.update(t, pose, box, True))

    def test_quick_sitting_with_upright_torso(self):
        self.assertFalse(any(self.simulate(0.4, upright=True)))

    def test_quick_fall_requires_model_support(self):
        for fps in (8, 15, 30):
            self.assertTrue(any(self.simulate(0.45, fps)))
        self.assertFalse(any(self.simulate(0.45, high=False)))

    def test_already_lying_and_isolated_pose_spike(self):
        gate = MotionFilter()
        for i in range(100):
            pose, box = example(0 if i == 35 else 1)
            self.assertFalse(gate.update(i / 20, pose, box, True))

    def test_lost_track(self):
        gate = MotionFilter()
        for i in range(30):
            gate.update(i / 20, *example(0), True)
        gate.pause()
        for i in range(50, 100):
            self.assertFalse(gate.update(i / 20, *example(1), True))

    def test_recovery_clears_confirmed_event(self):
        gate = MotionFilter()
        for i in range(70):
            progress = np.clip((i / 20 - 1) / 0.4, 0, 1)
            alarm = gate.update(i / 20, *example(progress), True)
        self.assertTrue(alarm)
        for i in range(70, 95):
            alarm = gate.update(i / 20, *example(0), True)
        self.assertFalse(alarm)


if __name__ == "__main__":
    unittest.main()


def test_dropout_after_witnessed_drop_requires_fresh_down_samples():
    gate = MotionFilter()
    for i in range(50):
        t = i / 20
        gate.update(t, *example(np.clip((t-1)/0.5, 0, 1)), False)
        if gate.anchor is not None:
            break
    assert gate.anchor is not None
    gate.pause()
    assert not gate.update(t + .60, *example(1), True)
    assert gate.update(t + .90, *example(1), True)


def test_sparse_cadence_rejects_missing_transition():
    for intermediate, expected in [(0, False), (.45, True)]:
        gate = MotionFilter()
        result = []
        for i, pose in enumerate([0, 0, 0, intermediate, 1, 1, 1, 1]):
            result.append(gate.update(i * .4, *example(pose), True))
        assert any(result) == expected


def test_sparse_slow_lie():
    assert not any(MotionTests().simulate(5, fps=2.5, jitter=True))


def test_gap_too_long_discards_drop():
    gate = MotionFilter()
    for i in range(40):
        gate.update(i/20, *example(np.clip((i-20)/8, 0, 1)), False)
    assert gate.anchor
    for i in range(70, 90):
        assert not gate.update(i/20, *example(1), True)


def test_low_overlap_preserves_local_track_but_not_distant_jump():
    from ai.t64.decision import CameraTest, overlap

    class Vision:
        def keypoints(self, image, box):
            return example(0)[0]

    gate = CameraTest(Vision(), None, .85)
    upright = np.array([200, 50, 260, 260])
    down = np.array([225, 230, 420, 290])
    assert overlap(upright, down) < .08
    gate.step(None, 0, upright)
    for i in range(4):
        gate.miss("Mất khớp")
    gate.step(None, .4, down)
    assert len(gate.frames) == 2
    gate.step(None, .6, down + 500)
    assert len(gate.frames) == 1
