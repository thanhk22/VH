import unittest
from ai.t64.fall_state_machine import FallStateMachine, FallState


class FallMemoryTests(unittest.TestCase):
    def test_sleep_high_score(self):
        f = FallStateMachine(enable_temporal=True)
        for i in range(20):
            state, alarm = f.update(i*.2, observed=True, down=True, score=.99,
                                    legacy_veto=True, safe_verified=True)
            self.assertFalse(alarm)
            self.assertEqual(state, FallState.NORMAL)

    def test_high_score_without_motion(self):
        f = FallStateMachine(enable_temporal=True)
        for i in range(10):
            self.assertFalse(f.update(i*.2, observed=True, down=True, score=.99,
                                      legacy_motion_eligible=True)[1])

    def test_slow_descent(self):
        f = FallStateMachine(enable_temporal=True)
        for i in range(20):
            self.assertFalse(f.update(i*.2, observed=True, down=i>12, score=.99,
                                      safe_verified=True, legacy_veto=True)[1])

    def test_gap_and_delayed_score(self):
        f = FallStateMachine(enable_temporal=True)
        self.assertEqual(f.update(0, observed=True, motion=True, score=.2)[0], FallState.SUSPECTED)
        self.assertEqual(f.update(.2, observed=False)[0], FallState.TRACK_LOST)
        self.assertFalse(f.update(.5, observed=True, down=True, score=.95,
                                  legacy_motion_eligible=True)[1])
        self.assertTrue(f.update(.85, observed=True, down=True, score=.1,
                                 legacy_motion_eligible=True)[1])
        self.assertEqual(f.update(1, observed=True, score=.01, safe_verified=True), (FallState.ALERT_LATCHED, False))
        f.acknowledge()
        self.assertEqual(f.state, FallState.UNKNOWN)

    def test_default_shadow_mode(self):
        f = FallStateMachine()
        f.update(0, observed=True, motion=True, down=True, score=.99)
        self.assertFalse(f.update(.4, observed=True, down=True, score=.99,
                                  legacy_motion_eligible=True)[1])
        self.assertTrue(f.update(.5, observed=True, legacy_confirmed=True)[1])
        self.assertFalse(f.update(.6, observed=False)[1])

    def test_expired_event_not_normal(self):
        f = FallStateMachine(enable_temporal=True)
        f.update(0, observed=True, motion=True, score=.99)
        f.update(.2, observed=False)
        self.assertEqual(f.update(4, observed=True, down=True, score=.99), (FallState.UNKNOWN, False))

    def test_veto_and_identity(self):
        f = FallStateMachine(enable_temporal=True)
        other = FallStateMachine(enable_temporal=True)
        f.update(0, observed=True, motion=True, score=.99, down=True)
        self.assertFalse(f.update(.4, observed=True, down=True, legacy_motion_eligible=True, legacy_veto=True)[1])
        self.assertFalse(other.update(.4, observed=True, down=True, score=.99, legacy_motion_eligible=True)[1])

    def test_unknown_breaks_down_timer(self):
        f = FallStateMachine(enable_temporal=True)
        f.update(0, observed=True, motion=True, down=True, score=.99)
        f.update(.2, observed=False)
        self.assertFalse(f.update(.4, observed=True, down=True, legacy_motion_eligible=True)[1])
        self.assertFalse(f.update(.5, observed=True, down=True, legacy_motion_eligible=True)[1])


if __name__ == '__main__': unittest.main()
