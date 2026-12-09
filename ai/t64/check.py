import json
import numpy as np
from .inference import MODELS

def check(vision, classifier):
    empty = np.zeros((480, 640, 3), np.uint8)
    if len(vision.people(empty)):
        raise RuntimeError("Kiem tra anh trong that bai.")
    pose = vision.keypoints(empty, np.array([100, 50, 400, 450]))
    if pose.shape != (17, 3) or not np.isfinite(pose).all():
        raise RuntimeError("Kiem tra RTMPose that bai.")
    t, j = np.ogrid[:64, :17]
    sample = np.stack([100+7*j+(t*(j+1))%19, 60+9*j+(2*t+j)%13,
                       0.75+((t+j)%5)*0.03], axis=-1).astype(np.float32)
    score = classifier.probability(sample)
    expected = json.loads((MODELS / "check_score.json").read_text())["p_fall"]
    if abs(score - expected) > 0.0001:
        raise RuntimeError(f"Sai ket qua doi chieu voi PyTorch ({score} / {expected}).")
    print(f"OK: YOLOX + RTMPose 17 khop + FSACNN 64 x 277 | P(Fall) mau kiem tra = {score:.6f}")


