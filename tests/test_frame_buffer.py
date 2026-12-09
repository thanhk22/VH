import unittest
import numpy as np
from services.frame_buffer import FrameBuffer


class FrameBufferTests(unittest.TestCase):
    def test_count_time_ownership(self):
        b = FrameBuffer(seconds=1, max_frames=2)
        img = np.zeros((20,20,3), np.uint8)
        b.append(0, img)
        img[:] = 9
        self.assertEqual(b.snapshot()[0][1].sum(), 0)
        self.assertFalse(b.snapshot()[0][1].flags.writeable)
        b.append(.5, img); b.append(.7, img)
        self.assertEqual([t for t,_ in b.snapshot()], [.5,.7])
        b.append(2, img)
        self.assertEqual([t for t,_ in b.snapshot()], [2])
        with self.assertRaises(ValueError): b.append(2, img)

    def test_byte_bound(self):
        b = FrameBuffer(max_bytes=100)
        img = np.zeros((5,5,3), np.uint8)
        b.append(0,img); b.append(1,img)
        self.assertEqual(len(b.snapshot()), 1)


if __name__ == '__main__': unittest.main()
