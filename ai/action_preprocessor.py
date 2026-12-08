"""
action_preprocessor.py
-----------------------
Toàn bộ logic tiền xử lý skeleton sequence cho pipeline nhận diện hành động.

Input : mảng keypoints thô từ pose estimator (RTMPose / YOLO-Pose…)
Output: tensor [T_FIXED, feature_dim] sẵn sàng đưa vào FSACNN

Sử dụng độc lập — không phụ thuộc training code.
"""

from __future__ import annotations

import math
import random
from typing import List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d

# ── Cấu hình phải khớp với training ──────────────────────────
T_FIXED        = 64          # độ dài chuỗi sau resample (v11: 64, không phải 30)
SMOOTH_WINDOW  = 3
VALID_FRAME_THR = 0.001

# BONE_PAIRS theo chuẩn COCO 17 joints
BONE_PAIRS: List[Tuple[int, int]] = [
    (0,1),(1,2),(2,3),(3,4),(1,5),(5,6),(6,7),
    (1,8),(8,9),(9,10),(1,11),(11,12),(12,13),
    (0,14),(14,16),(0,15),(15,17)
]


# ─────────────────────────────────────────────────────────────
# Bước 1: Chuẩn hoá shape đầu vào
# ─────────────────────────────────────────────────────────────

def infer_frame_sequence(array: np.ndarray) -> np.ndarray:
    """
    Chuyển array bất kỳ thành [T, F] float32.

    Xử lý các shape thường gặp từ pose estimator:
    - [T, J, 2], [T, J, 3]  → flatten → [T, J*C]
    - [T, J*C]              → giữ nguyên
    - [C, J, T], [J, C, T]  → transpose rồi flatten

    Args:
        array: output thô từ pose estimator
    Returns:
        seq: [T, num_joints * coord_dim]
    """
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim == 3:
        if arr.shape[-1] in (2, 3):   # [T, J, C] chuẩn
            pass
        elif arr.shape[0] in (2, 3):  # [C, J, T] → transpose
            arr = np.transpose(arr, (1, 2, 0))
        else:
            arr = arr.reshape(arr.shape[0], -1)
    elif arr.ndim == 4:
        if arr.shape[0] in (2, 3):
            arr = np.transpose(arr, (1, 2, 3, 0))
        elif arr.shape[1] in (2, 3):
            arr = np.transpose(arr, (0, 2, 3, 1))

    if arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)
    return arr.astype(np.float32)


# ─────────────────────────────────────────────────────────────
# Bước 2: Normalize skeleton (loại bỏ ảnh hưởng vị trí & tầm vóc)
# ─────────────────────────────────────────────────────────────

def _to_tvc(seq: np.ndarray):
    """[T, F] → [T, J, C], trả về (seq_3d, num_joints, coord_dim)"""
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim != 2:
        seq = seq.reshape(seq.shape[0], -1)
    fd = seq.shape[1]
    coord_dim = 3 if fd % 3 == 0 else (2 if fd % 2 == 0 else 0)
    if coord_dim == 0:
        return seq[:, None, :], 1, fd
    nj = fd // coord_dim
    return seq.reshape(seq.shape[0], nj, coord_dim), nj, coord_dim


def _from_tvc(s: np.ndarray) -> np.ndarray:
    return s.reshape(s.shape[0], -1).astype(np.float32)


def normalize_skeleton(seq: np.ndarray) -> np.ndarray:
    """
    Chuẩn hoá skeleton:
    - Dịch về hip center = (0, 0)
    - Scale theo chiều dài thân (torso length)

    Kết quả bất biến với vị trí trong frame và kích thước người.
    """
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim != 2 or seq.shape[0] == 0:
        return seq
    seq_tvc, nj, cd = _to_tvc(seq)
    if cd < 2 or nj < 2:
        return seq

    # Hip center: ưu tiên joint 8, rồi 11/12, rồi 9/12
    hip_center = None
    for cands in ([8], [11, 12], [9, 12], [8, 11]):
        valid = [i for i in cands if i < nj]
        if not valid:
            continue
        hc = seq_tvc[:, valid, :cd].mean(axis=1)
        if np.isfinite(hc).all():
            hip_center = hc
            break
    if hip_center is None:
        return seq

    # Upper anchor: joint 1, hoặc trung bình vai
    upper_anchor = None
    for cands in ([1], [5, 6], [2, 5]):
        valid = [i for i in cands if i < nj]
        if not valid:
            continue
        ua = seq_tvc[:, valid, :cd].mean(axis=1)
        if np.isfinite(ua).all():
            upper_anchor = ua
            break
    if upper_anchor is None:
        return seq

    torso_vec  = upper_anchor[:, :2] - hip_center[:, :2]
    torso_len  = np.linalg.norm(torso_vec, axis=1)
    valid_lens = torso_len[np.isfinite(torso_len) & (torso_len > 1e-6)]
    if valid_lens.size == 0:
        return seq
    scale = float(np.median(valid_lens))
    if not np.isfinite(scale) or scale <= 1e-6:
        return seq

    centered = seq_tvc.copy()
    centered[:, :, :cd] -= hip_center[:, None, :cd]
    centered[:, :, :cd] /= scale
    return _from_tvc(centered)


# ─────────────────────────────────────────────────────────────
# Bước 3: Lọc frame rác & làm mượt
# ─────────────────────────────────────────────────────────────

def filter_valid_frames(seq: np.ndarray,
                         threshold: float = VALID_FRAME_THR,
                         is_train: bool = False) -> np.ndarray:
    """
    Loại bỏ frame không hợp lệ.

    - is_train=True : loại cả frame "đứng yên" (var nhỏ) — data augmentation
    - is_train=False: chỉ loại frame zero tuyệt đối — dùng khi inference
      (QUAN TRỌNG: test sequence thường ngắn hơn train ~2x,
       không nên lọc aggressive thêm)
    """
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim != 2 or seq.shape[0] <= 1:
        return seq

    keep = np.ones(seq.shape[0], dtype=bool)
    keep[np.all(np.abs(seq) < 1e-8, axis=1)] = False  # frame zero tuyệt đối

    if is_train:
        for t in range(1, seq.shape[0]):
            if keep[t] and np.var(seq[t] - seq[t-1]) < threshold:
                keep[t] = False

    filtered = seq[keep]
    if len(filtered) == 0:
        filtered = seq[:1]
    if len(filtered) == 1:
        filtered = np.tile(filtered, (2, 1))
    return filtered.astype(np.float32)


def smooth_sequence(seq: np.ndarray, window: int = SMOOTH_WINDOW) -> np.ndarray:
    """Gaussian smoothing theo trục thời gian — giảm jitter của pose estimator."""
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim != 2 or seq.shape[0] <= 1:
        return seq
    return gaussian_filter1d(
        seq, sigma=max(0.5, window / 3.0), axis=0, mode="nearest"
    ).astype(np.float32)


# ─────────────────────────────────────────────────────────────
# Bước 4: Resample về T_FIXED
# ─────────────────────────────────────────────────────────────

def resample_to_t(seq: np.ndarray, target_t: int) -> np.ndarray:
    """
    Linear interpolation để resample chuỗi T frames → target_t frames.

    Khác uniform_sample (bỏ frame): interpolation GIỮ toàn bộ motion pattern.
    Đây là cách duy nhất đúng để align T_input với T_FIXED của model.
    """
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim != 2:
        seq = seq.reshape(seq.shape[0], -1)
    T, F = seq.shape
    if T == target_t:
        return seq
    if T == 0:
        return np.zeros((target_t, F), dtype=np.float32)
    if T == 1:
        return np.tile(seq, (target_t, 1))

    x_old = np.linspace(0.0, 1.0, T)
    x_new = np.linspace(0.0, 1.0, target_t)
    out   = np.zeros((target_t, F), dtype=np.float32)
    for i in range(F):
        out[:, i] = np.interp(x_new, x_old, seq[:, i])
    return out


# ─────────────────────────────────────────────────────────────
# Bước 5: Feature engineering
# ─────────────────────────────────────────────────────────────

def _compute_bone_angles(seq: np.ndarray) -> np.ndarray:
    seq_tvc, nj, cd = _to_tvc(seq)
    angles = []
    for (a, b) in BONE_PAIRS:
        if a < nj and b < nj:
            vec = seq_tvc[:, b, :cd] - seq_tvc[:, a, :cd]
            norms = np.linalg.norm(vec, axis=1, keepdims=True)
            vec_n = vec / (norms + 1e-8)
            if cd >= 2:
                angle = np.arctan2(vec_n[:, 1], vec_n[:, 0])
                angles.append(angle[:, None])
    return np.concatenate(angles, axis=1).astype(np.float32) if angles \
           else np.zeros((seq.shape[0], 0), dtype=np.float32)


def _compute_inter_joint_distances(seq: np.ndarray) -> np.ndarray:
    """Khoảng cách giữa các joint quan trọng: tay-miệng, tay-tay…"""
    seq_tvc, nj, cd = _to_tvc(seq)
    IMPORTANT_PAIRS = [(4, 7), (4, 0), (7, 0), (4, 10), (7, 13), (10, 13)]
    dists = []
    for (a, b) in IMPORTANT_PAIRS:
        if a < nj and b < nj:
            d = np.linalg.norm(
                seq_tvc[:, a, :cd] - seq_tvc[:, b, :cd], axis=1, keepdims=True
            )
            dists.append(d)
    return np.concatenate(dists, axis=1).astype(np.float32) if dists \
           else np.zeros((seq.shape[0], 0), dtype=np.float32)


def _compute_speed_normalized_velocity(seq: np.ndarray) -> np.ndarray:
    """
    Velocity chia cho tốc độ trung bình — bất biến với tốc độ thực hiện action.
    Đây là feature cốt lõi giúp model generalize khi T thay đổi.
    """
    vel = np.zeros_like(seq, dtype=np.float32)
    vel[1:] = seq[1:] - seq[:-1]
    speeds = np.linalg.norm(vel, axis=1)
    median_speed = float(np.median(speeds[speeds > 1e-6])) \
                   if (speeds > 1e-6).any() else 1.0
    return (vel / (median_speed + 1e-8)).astype(np.float32)


def _compute_relative_joint_positions(seq: np.ndarray) -> np.ndarray:
    """Joint positions tương đối so với hip center."""
    seq_tvc, nj, cd = _to_tvc(seq)
    hip_joints = [i for i in [8, 11, 9, 12] if i < nj]
    if not hip_joints:
        return seq
    hip = seq_tvc[:, hip_joints, :cd].mean(axis=1, keepdims=True)
    rel = seq_tvc[:, :, :cd] - hip
    return _from_tvc(np.concatenate([rel, seq_tvc[:, :, cd:]], axis=2))


def augment_features(seq: np.ndarray) -> np.ndarray:
    """
    Tính 7 nhóm feature từ skeleton sequence [T, F]:

    1. coords        : toạ độ khớp đã normalize_skeleton
    2. rel_joints    : vị trí tương đối với hip (robust hơn absolute)
    3. vel_norm      : speed-normalized velocity — KEY FIX domain shift
    4. acc           : gia tốc (temporal pattern)
    5. bone_angles   : hướng từng xương
    6. inter_dists   : khoảng cách giữa các joint quan trọng
    7. motion_energy : rolling mean của |vel| theo window=5

    Returns:
        feat: [T, feature_dim]  — feature_dim thường ~136 tuỳ num_joints
    """
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim != 2:
        seq = seq.reshape(seq.shape[0], -1)

    coords     = seq
    rel_joints = _compute_relative_joint_positions(seq)
    vel_norm   = _compute_speed_normalized_velocity(seq)

    acc = np.zeros_like(seq, dtype=np.float32)
    if seq.shape[0] >= 3:
        vel_raw = np.zeros_like(seq)
        vel_raw[1:] = seq[1:] - seq[:-1]
        acc[2:] = vel_raw[2:] - vel_raw[1:-1]

    bone_angles = _compute_bone_angles(seq)
    inter_dists = _compute_inter_joint_distances(seq)

    vel_abs      = np.abs(vel_norm)
    win          = 5
    motion_energy = np.zeros((seq.shape[0], seq.shape[1]), dtype=np.float32)
    for t in range(seq.shape[0]):
        start = max(0, t - win // 2)
        end   = min(seq.shape[0], t + win // 2 + 1)
        motion_energy[t] = vel_abs[start:end].mean(axis=0)

    parts = [coords, rel_joints, vel_norm, acc]
    if bone_angles.shape[1] > 0:
        parts.append(bone_angles)
    if inter_dists.shape[1] > 0:
        parts.append(inter_dists)
    parts.append(motion_energy)

    return np.concatenate(parts, axis=-1).astype(np.float32)


# ─────────────────────────────────────────────────────────────
# API chính: SkeletonPreprocessor
# ─────────────────────────────────────────────────────────────

class SkeletonPreprocessor:
    """
    Lớp tiền xử lý skeleton, dùng để nhúng vào pipeline thực tế.

    Ví dụ sử dụng:
        preprocessor = SkeletonPreprocessor()
        # accumulate 1 window đủ T frames
        for frame_kps in pose_estimator:
            tensor = preprocessor.add_frame(frame_kps)
            if tensor is not None:
                pred = pipeline.predict(tensor)

    HOẶC xử lý cả window 1 lần:
        tensor = preprocessor.process_window(keypoint_sequence)
        pred = pipeline.predict(tensor)
    """

    def __init__(self, target_t: int = T_FIXED):
        self.target_t   = target_t
        self._buffer: List[np.ndarray] = []
        self.feature_dim: Optional[int] = None

    # ── Per-frame buffer (realtime) ───────────────────────────

    def add_frame(self, keypoints: np.ndarray,
                  window_size: int = T_FIXED) -> Optional[np.ndarray]:
        """
        Thêm 1 frame keypoints vào buffer.
        Khi đủ window_size frames → trả về tensor [1, T, F].
        Gọi liên tục từ vòng lặp camera.

        Args:
            keypoints   : [J, C] hoặc [J*C] — keypoints của 1 frame
            window_size : số frame cần tích luỹ trước khi predict
        Returns:
            tensor [1, T, F] nếu đủ frames, None nếu chưa đủ
        """
        kp = np.asarray(keypoints, dtype=np.float32).flatten()
        self._buffer.append(kp)

        if len(self._buffer) >= window_size:
            seq = np.stack(self._buffer[-window_size:], axis=0)  # [W, J*C]
            self._buffer = self._buffer[-window_size:]            # sliding window
            return self.process_window(seq)
        return None

    def clear_buffer(self):
        self._buffer.clear()

    # ── Xử lý 1 window hoàn chỉnh ────────────────────────────

    def process_window(self, keypoint_sequence: np.ndarray) -> np.ndarray:
        """
        Xử lý 1 window skeleton sequence thô → tensor sẵn sàng đưa vào model.

        Args:
            keypoint_sequence: [T_raw, J, C] hoặc [T_raw, J*C]
                               T_raw có thể khác T_FIXED (sẽ được resample)
        Returns:
            feat_tensor: [1, T_FIXED, feature_dim]  (numpy float32)
                         → dùng torch.from_numpy(...) để convert sang tensor
        """
        seq = infer_frame_sequence(keypoint_sequence)
        seq = normalize_skeleton(seq)
        seq = filter_valid_frames(seq, VALID_FRAME_THR, is_train=False)
        seq = smooth_sequence(seq, SMOOTH_WINDOW)
        seq = resample_to_t(seq, self.target_t)
        feat = augment_features(seq)

        if self.feature_dim is None:
            self.feature_dim = feat.shape[1]

        return feat[np.newaxis, :, :].astype(np.float32)   # [1, T, F]

    def process_window_tta(self, keypoint_sequence: np.ndarray,
                            n_crops: int = 5) -> List[np.ndarray]:
        """
        TTA: trả về n_crops biến thể tốc độ khác nhau của cùng 1 window.
        Dùng khi cần accuracy cao (offline / non-realtime).

        Returns:
            list of [1, T_FIXED, feature_dim]
        """
        seq = infer_frame_sequence(keypoint_sequence)
        seq = normalize_skeleton(seq)
        seq = filter_valid_frames(seq, VALID_FRAME_THR, is_train=False)
        seq = smooth_sequence(seq, SMOOTH_WINDOW)

        crops = []
        # crop 0: baseline (không augment)
        crops.append(resample_to_t(seq, self.target_t))

        # crop 1..n: speed augmented
        speed_values = [
            0.4 + (2.5 - 0.4) * i / max(n_crops - 1, 1)
            for i in range(n_crops - 1)
        ]
        T = seq.shape[0]
        for spd in speed_values:
            new_T = max(8, int(T / spd))
            aug   = resample_to_t(seq, new_T)
            crops.append(resample_to_t(aug, self.target_t))

        result = []
        for c in crops:
            feat = augment_features(c)
            result.append(feat[np.newaxis, :, :].astype(np.float32))
        return result
