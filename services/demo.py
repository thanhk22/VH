"""Only constructed in explicit simulation mode."""

import math


def frame_at(t, width, height):
    import numpy as np
    import cv2

    frame = np.full((height, width, 3), (53, 45, 32), np.uint8)
    for y in range(0, height, 32):
        cv2.line(frame, (0, y), (width, y), (61, 53, 40), 1)
    cv2.putText(
        frame,
        "SIMULATION",
        (18, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (174, 205, 187),
        1,
        cv2.LINE_AA,
    )
    return frame


def people_at(t, w, h, threshold):
    x = w * (0.5 + 0.20 * math.sin(t / 8))
    xy = [
        (0, -0.29),
        (-0.02, -0.31),
        (0.02, -0.31),
        (-0.04, -0.29),
        (0.04, -0.29),
        (-0.07, -0.17),
        (0.07, -0.17),
        (-0.10, -0.03),
        (0.10, -0.03),
        (-0.12, 0.08),
        (0.12, 0.08),
        (-0.05, 0.05),
        (0.05, 0.05),
        (-0.055, 0.2),
        (0.055, 0.2),
        (-0.065, 0.34),
        (0.065, 0.34),
    ]
    down = 34 < t % 65 < 42
    pts = [
        [x + (dy if down else dx) * h, h * 0.52 + (dx if down else dy) * h, 0.94]
        for dx, dy in xy
    ]
    xs, ys = zip(*[(p[0], p[1]) for p in pts])
    prob = 0.92 if down else 0.08
    return [
        dict(
            id=1,
            box=[min(xs) - 8, min(ys) - 8, max(xs) + 8, max(ys) + 8],
            points=pts,
            label="Abnormal" if prob >= threshold else "Normal",
            confidence=prob if prob >= threshold else 1 - prob,
            abnormal=prob,
        )
    ]


def reading_at(t):
    if 51 < t % 65 < 57:
        return "no_contact", None, None
    return (
        "ok",
        round(74 + 4 * math.sin(t / 5), 1),
        round((88 if 19 < t % 65 < 40 else 97) + 0.5 * math.sin(t / 3), 1),
    )
