"""CPU inference for the three local ONNX models."""
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .features import window_features

MODELS = Path(__file__).resolve().parent / "models"
POSE_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
POSE_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def open_model(name, threads=2):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(MODELS / name), options,
                                providers=["CPUExecutionProvider"])


def thresholds():
    with (MODELS / "val_threshold_sweep.csv").open(encoding="utf-8") as fp:
        best = max(csv.DictReader(fp), key=lambda r: (float(r["f1"]), float(r["recall"])))
    summary = json.loads((MODELS / "summary_fall.json").read_text(encoding="utf-8"))
    return {
        "default": 0.75,
        "best-f1": float(best["thr"]),
        "notebook": float(summary["threshold"]),
    }


def image_tensor(image):
    return np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)


class Vision:
    def __init__(self, threads=2):
        self.det = open_model("yolox_tiny_person.onnx", threads)
        self.pose = open_model("rtmpose_t_coco17.onnx", threads)
        self.pose_ms = 0.0

    def detections(self, frame):
        h, w = frame.shape[:2]
        scale = 416 / max(h, w)
        sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
        padded = np.full((416, 416, 3), 114, np.uint8)
        padded[:sh, :sw] = cv2.resize(frame, (sw, sh))
        dets, labels = self.det.run(["dets", "labels"], {"input": image_tensor(padded)})
        rows = dets[0, (labels[0] == 0) & (dets[0, :, 4] >= 0.15)]
        boxes = np.clip(rows[:, :4] / [sw / w, sh / h, sw / w, sh / h], 0, [w, h, w, h])
        return np.column_stack((boxes, rows[:, 4])).astype(np.float32)[(boxes[:, 2] - boxes[:, 0] >= 4) & (boxes[:, 3] - boxes[:, 1] >= 4)]

    def people(self, frame):
        return self.detections(frame)[:, :4]

    def keypoints(self, frame, box):
        started = time.perf_counter()
        x1, y1, x2, y2 = box
        center = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
        crop_width = max(x2 - x1, (y2 - y1) * 192 / 256) * 1.25
        factor = 192 / crop_width
        affine = np.array([[factor, 0, 96 - center[0] * factor],
                           [0, factor, 128 - center[1] * factor]], dtype=np.float32)
        crop = cv2.warpAffine(frame, affine, (192, 256), flags=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        inp = image_tensor((rgb - POSE_MEAN) / POSE_STD)
        sx, sy = self.pose.run(["simcc_x", "simcc_y"], {"input": inp})
        px = (sx[0].argmax(axis=1) / 2 - 96) / factor + center[0]
        py = (sy[0].argmax(axis=1) / 2 - 128) / factor + center[1]
        confidence = np.clip((sx[0].max(axis=1) + sy[0].max(axis=1)) / 2, 0, 1)
        result = np.column_stack([px, py, confidence]).astype(np.float32)
        self.pose_ms = 1000*(time.perf_counter()-started)
        return result


class FallClassifier:
    def __init__(self, threads=2):
        self.session = open_model("fall_best.onnx", threads)
        self.last_ms = 0.0

    def probability(self, poses):
        started = time.perf_counter()
        features = window_features(poses)
        logits = self.session.run(["logits"], {"features": features[None]})[0][0]
        exps = np.exp(logits - logits.max())
        score = float(exps[1] / exps.sum())
        if not np.isfinite(score):
            raise ValueError("The classifier produced an invalid probability.")
        self.last_ms = 1000*(time.perf_counter()-started)
        return score
