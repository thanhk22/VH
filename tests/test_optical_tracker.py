import unittest
import cv2
import numpy as np
from ai.t64.optical_tracker import OpticalTracker


class OpticalTests(unittest.TestCase):
    def test_translation_and_expiry(self):
        rng = np.random.default_rng(42)
        img = np.zeros((240,320), np.uint8)
        img[40:180,90:180] = rng.integers(0,256,(140,90),dtype=np.uint8)
        tracker = OpticalTracker()
        self.assertTrue(tracker.seed(img,[90,40,180,180],0))
        shifted = cv2.warpAffine(img,np.float32([[1,0,8],[0,1,5]]),(320,240))
        result = tracker.update(shifted,.05)
        self.assertIsNotNone(result)
        self.assertTrue(result.predicted)
        np.testing.assert_allclose(result.box,[98,45,188,185],atol=3)
        self.assertIsNone(tracker.update(shifted,1))

    def test_servo_and_blank(self):
        img = np.random.default_rng(9).integers(0,256,(240,320),dtype=np.uint8)
        tracker = OpticalTracker()
        self.assertTrue(tracker.seed(img,[90,40,180,180],0))
        self.assertIsNone(tracker.update(img,.05,camera_moving=True))
        self.assertFalse(tracker.seed(np.zeros_like(img),[90,40,180,180],.1))


if __name__ == '__main__': unittest.main()
