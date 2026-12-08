"""Use original MM configs with the exact local checkpoints, on CPU."""

from types import SimpleNamespace
import time
import numpy as np
from .actions import COCO, WEIGHTS, StageOne, TrackActions, verify_weights
from config import ROOT


class Pipeline:
    def __init__(self, threads=2):
        import torch
        import cv2
        from mmengine.config import Config
        from mmdet.apis import init_detector
        from mmpose.apis import init_model
        from .bytetrack.byte_tracker_full import BYTETracker

        verify_weights()
        torch.set_num_threads(threads)
        cv2.setNumThreads(1)
        conf = ROOT / "ai/configs"
        det_cfg = Config.fromfile(str(next(conf.glob("rtmdet*.py"))))
        pose_cfg = Config.fromfile(str(next(conf.glob("rtmpose*.py"))))
        # These URLs are for training initialization. Both local checkpoints are complete.
        for cfg in (det_cfg, pose_cfg):
            cfg.model.backbone.init_cfg = None
        self.det = init_detector(
            det_cfg, str(next(WEIGHTS.glob("rtmdet*.pth"))), device="cpu"
        )
        from mmdet.utils import get_test_pipeline_cfg
        from mmcv.transforms import Compose

        transforms = get_test_pipeline_cfg(self.det.cfg.copy())
        transforms[0].type = "mmdet.LoadImageFromNDArray"
        self.det_transform = Compose(transforms)
        self.pose = init_model(
            pose_cfg, str(WEIGHTS / "rtmpose_tiny.pth"), device="cpu"
        )
        names = self.pose.dataset_meta["keypoint_id2name"]
        if (
            tuple(names[i] for i in range(17)) != COCO
            or self.det.bbox_head.num_classes != 1
        ):
            raise ValueError("Metadata detector/pose không khớp person/COCO-17")
        self.tracker_type = BYTETracker
        self.actions = TrackActions(StageOne())
        self.reset()

    def reset(self):
        self.tracker = self.tracker_type(
            SimpleNamespace(
                track_thresh=0.5, track_buffer=30, match_thresh=0.8, mot20=False
            )
        )
        self.actions.clips.clear()

    def process(self, frame, threshold, timestamp=None):
        from mmdet.apis import inference_detector
        from mmpose.apis import inference_topdown
        from mmengine.registry import DefaultScope

        now = time.monotonic() if timestamp is None else timestamp
        self.actions.expire(now)
        with DefaultScope.overwrite_default_scope("mmdet"):
            pred = (
                inference_detector(self.det, frame, test_pipeline=self.det_transform)
                .pred_instances.cpu()
                .numpy()
            )
        good = (pred.labels == 0) & (pred.scores > 0.1)
        boxes = np.column_stack((pred.bboxes[good], pred.scores[good])).astype(
            np.float32
        )
        tracks = self.tracker.update(boxes, frame.shape[:2], frame.shape[:2])
        h, w = frame.shape[:2]
        people = []
        for track in tracks:
            x1, y1, x2, y2 = np.clip(
                track.tlbr, [0, 0, 0, 0], [w - 1, h - 1, w - 1, h - 1]
            )
            if x2 > x1 + 2 and y2 > y1 + 2:
                people.append(
                    dict(id=int(track.track_id), box=list(map(float, (x1, y1, x2, y2))))
                )
        if people:
            with DefaultScope.overwrite_default_scope("mmpose"):
                poses = inference_topdown(
                    self.pose,
                    frame,
                    np.asarray([p["box"] for p in people], np.float32),
                    bbox_format="xyxy",
                )
            if len(poses) != len(people):
                raise RuntimeError("Số kết quả pose khác số track")
            for person, sample in zip(people, poses):
                result = sample.pred_instances
                points = np.column_stack(
                    (result.keypoints[0], result.keypoint_scores[0])
                )
                label, conf, prob = self.actions.observe(
                    person["id"], points, now, threshold
                )
                person.update(
                    points=points.tolist(), label=label, confidence=conf, abnormal=prob
                )
        return people
