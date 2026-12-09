"""Bounded event JPEG, never opens a second camera."""
import logging
import os
import time

MAX_JPEG = 256 * 1024
LOG = logging.getLogger(__name__)


def enabled(kind):
    kind = kind.removeprefix('test_').split(':')[0]
    return kind == 'red' and os.getenv('VH_EMAIL_IMAGE_RED', '1') == '1'


def capture_fall_snapshot(frame, captured, person):
    """Annotate a private copy of the exact confirmed observation, not a new frame."""
    try:
        import cv2
        image = frame.copy()
        h, w = image.shape[:2]
        box = person.get('box')
        if box is not None and len(box) == 4:
            x1, y1, x2, y2 = (int(round(float(v))) for v in box)
            x1, x2 = sorted((max(0, min(w-1, x1)), max(0, min(w-1, x2))))
            y1, y2 = sorted((max(0, min(h-1, y1)), max(0, min(h-1, y2))))
            color = (0, 0, 255)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            score = person.get('confidence')
            if score is None:
                score = person.get('abnormal')
            text = f"#{person['id']} FALL" + (f" P(event) {score:.0%}" if score is not None else "")
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = max(.35, min(.65, w/900))
            (tw, th), baseline = cv2.getTextSize(text, font, scale, 1)
            x = max(0, min(x1, w-tw-6))
            y = max(th+4, min(h-baseline-2, y1-4))
            cv2.rectangle(image, (x, max(0, y-th-4)), (min(w-1,x+tw+5), min(h-1,y+baseline)), color, -1)
            cv2.putText(image, text, (x+2,y), font, scale, (255,255,255), 1, cv2.LINE_AA)
        return capture_snapshot(image, captured)
    except Exception:
        LOG.warning('Không vẽ được khung đỏ; thử gửi ảnh gốc', exc_info=True)
        return capture_snapshot(frame, captured)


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
