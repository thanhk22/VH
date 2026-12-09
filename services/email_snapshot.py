"""Bounded event JPEG, never opens a second camera."""
import logging
import os
import time

MAX_JPEG = 256 * 1024
LOG = logging.getLogger(__name__)


def enabled(kind):
    kind = kind.removeprefix('test_').split(':')[0]
    return kind in ('red', 'orange') and os.getenv(
        'VH_EMAIL_IMAGE_' + kind.upper(), '1' if kind == 'red' else '0') == '1'


def capture_snapshot(frame, captured):
    """Return (JPEG, wall-clock capture timestamp); failure is non-fatal."""
    try:
        import cv2
        h, w = frame.shape[:2]
        if not h or not w:
            return None
        scale = min(1., 640 / w, 480 / h)
        if scale < 1:
            frame = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))),
                               interpolation=cv2.INTER_AREA)
        for quality in (78, 60, 40):
            ok, data = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if ok and 0 < data.nbytes <= MAX_JPEG:
                return data.tobytes(), time.time() - max(0., time.monotonic() - captured)
    except Exception:
        LOG.warning('Không tạo được ảnh email; vẫn gửi cảnh báo', exc_info=True)
    return None
