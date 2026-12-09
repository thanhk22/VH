from collections import deque
from dataclasses import dataclass, field
from hashlib import sha256
import numpy as np

from config import ROOT
from .action_preprocessor import SkeletonPreprocessor

WEIGHTS = ROOT / "weights"
COCO = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)


def verify_weights():
    for line in (WEIGHTS / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum không khớp: {name}")


class StageOne:
    def __init__(self):
        import torch
        from .model import FSACNN

        self.processor = SkeletonPreprocessor()
        self.model = FSACNN(input_dim=277, num_classes=2)
        state = torch.load(
            WEIGHTS / "stage1_best.pt", map_location="cpu", weights_only=True
        )
        self.model.load_state_dict(state, strict=True)
        self.model.eval()

    def __call__(self, window):
        import torch

        features = self.processor.process_window(np.stack(window))
        if features.shape != (1, 64, 277) or not np.isfinite(features).all():
            raise ValueError("Stage 1 yêu cầu tensor hữu hạn [1,64,277]")
        with torch.inference_mode():
            logits = self.model(torch.from_numpy(features))
            if logits.shape != (1, 2) or not torch.isfinite(logits).all():
                raise ValueError("Đầu ra Stage 1 không hợp lệ")
            return float(logits.softmax(dim=1)[0, 1])


@dataclass
class Clip:
    frames: deque = field(default_factory=lambda: deque(maxlen=64))
    count: int = 0
    last: float = 0
    probability: float | None = None


class TrackActions:
    def __init__(self, predict):
        self.predict = predict
        self.clips = {}

    def expire(self, now):
        self.clips = {i: c for i, c in self.clips.items() if now - c.last <= 2}

    def observe(self, track_id, points, now, threshold):
        p = np.asarray(points, dtype=np.float32)
        if p.shape != (17, 3) or not np.isfinite(p).all():
            raise ValueError("COCO-17 yêu cầu 17 bộ (x, y, score)")
        valid = (p[:, 2] >= 0.15) & np.any(p[:, :2] != 0, axis=1)
        if valid.sum() < 6:
            self.clips.pop(track_id, None)
            return "Unknown", None, None
        c = self.clips.setdefault(track_id, Clip())
        c.frames.append(p.copy())
        c.count += 1
        c.last = now
        if c.count >= 15 and (c.count - 15) % 2 == 0:
            c.probability = self.predict(c.frames)
        prob = c.probability
        if prob is None:
            return "Warmup", None, None
        return (
            ("Abnormal", prob, prob)
            if prob >= threshold
            else ("Normal", 1 - prob, prob)
        )
