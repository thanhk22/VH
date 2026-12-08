"""Inference feature functions from the supplied training notebook."""
from typing import List, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d

def _to_tvc(seq: np.ndarray):
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim != 2: seq = seq.reshape(seq.shape[0], -1)
    fd = seq.shape[1]
    coord_dim = 3 if fd % 3 == 0 else (2 if fd % 2 == 0 else 0)
    if coord_dim == 0: return seq[:, None, :], 1, fd
    nj = fd // coord_dim
    return seq.reshape(seq.shape[0], nj, coord_dim), nj, coord_dim

def _from_tvc(s): return s.reshape(s.shape[0], -1).astype(np.float32)

def normalize_skeleton(seq: np.ndarray) -> np.ndarray:
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim != 2 or seq.shape[0] == 0: return seq
    seq_tvc, nj, cd = _to_tvc(seq)
    if cd < 2 or nj < 2: return seq

    hip_center = None
    for cands in ([8], [11, 12], [9, 12], [8, 11]):
        valid = [i for i in cands if i < nj]
        if not valid: continue
        hc = seq_tvc[:, valid, :cd].mean(axis=1)
        if np.isfinite(hc).all(): hip_center = hc; break
    if hip_center is None: return seq

    upper_anchor = None
    for cands in ([1], [5, 6], [2, 5]):
        valid = [i for i in cands if i < nj]
        if not valid: continue
        ua = seq_tvc[:, valid, :cd].mean(axis=1)
        if np.isfinite(ua).all(): upper_anchor = ua; break
    if upper_anchor is None: return seq

    torso_vec = upper_anchor[:, :2] - hip_center[:, :2]
    torso_len = np.linalg.norm(torso_vec, axis=1)
    valid_lens = torso_len[np.isfinite(torso_len) & (torso_len > 1e-6)]
    if valid_lens.size == 0: return seq
    scale = float(np.median(valid_lens))
    if not np.isfinite(scale) or scale <= 1e-6: return seq

    centered = seq_tvc.copy()
    centered[:, :, :cd] -= hip_center[:, None, :cd]
    centered[:, :, :cd] /= scale
    return _from_tvc(centered)

def smooth_sequence(seq: np.ndarray, window: int = 3) -> np.ndarray:
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim != 2 or seq.shape[0] <= 1: return seq
    return gaussian_filter1d(seq, sigma=max(0.5, window/3.0), axis=0, mode="nearest").astype(np.float32)

def filter_valid_frames(seq: np.ndarray, threshold: float = 0.001,
                         is_train: bool = True) -> np.ndarray:
    """
    [v11 FIX 2] Chỉ lọc frame "đứng yên" khi training.
    Khi inference (is_train=False): chỉ xóa frame zero tuyệt đối,
    KHÔNG xóa frame ít thay đổi — tránh làm ngắn thêm T_test vốn đã ngắn.
    Test set: T≈109 vs Train: T≈213. Bộ lọc aggressive có thể xóa thêm 10-30% frames.
    """
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim != 2 or seq.shape[0] <= 1: return seq
    keep = np.ones(seq.shape[0], dtype=bool)
    keep[np.all(np.abs(seq) < 1e-8, axis=1)] = False
    if is_train:
        for t in range(1, seq.shape[0]):
            if keep[t] and np.var(seq[t] - seq[t-1]) < threshold:
                keep[t] = False
    filtered = seq[keep]
    if len(filtered) == 0: filtered = seq[:1]
    if len(filtered) == 1: filtered = np.tile(filtered, (2, 1))
    return filtered.astype(np.float32)

def resample_to_t(seq: np.ndarray, target_t: int) -> np.ndarray:
    """Linear interpolation — giữ đầy đủ motion pattern."""
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim != 2: seq = seq.reshape(seq.shape[0], -1)
    T, F = seq.shape
    if T == target_t: return seq
    if T == 0: return np.zeros((target_t, F), dtype=np.float32)
    if T == 1: return np.tile(seq, (target_t, 1))
    x_old = np.linspace(0.0, 1.0, T)
    x_new = np.linspace(0.0, 1.0, target_t)
    out = np.zeros((target_t, F), dtype=np.float32)
    for i in range(F):
        out[:, i] = np.interp(x_new, x_old, seq[:, i])
    return out

BONE_PAIRS: List[Tuple[int, int]] = [
    (0,1),(1,2),(2,3),(3,4),(1,5),(5,6),(6,7),
    (1,8),(8,9),(9,10),(1,11),(11,12),(12,13),
    (0,14),(14,16),(0,15),(15,17)
]

def compute_bone_angles(seq: np.ndarray) -> np.ndarray:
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
    return np.concatenate(angles, axis=1).astype(np.float32) if angles else np.zeros((seq.shape[0], 0), dtype=np.float32)

def compute_inter_joint_distances(seq: np.ndarray) -> np.ndarray:
    """Khoảng cách giữa các joint quan trọng: tay-miệng, tay-tay, v.v."""
    seq_tvc, nj, cd = _to_tvc(seq)
    IMPORTANT_PAIRS = [(4,7),(4,0),(7,0),(4,10),(7,13),(10,13)]
    dists = []
    for (a, b) in IMPORTANT_PAIRS:
        if a < nj and b < nj:
            d = np.linalg.norm(seq_tvc[:, a, :cd] - seq_tvc[:, b, :cd], axis=1, keepdims=True)
            dists.append(d)
    return np.concatenate(dists, axis=1).astype(np.float32) if dists else np.zeros((seq.shape[0], 0), dtype=np.float32)

def compute_speed_normalized_velocity(seq: np.ndarray) -> np.ndarray:
    """
    [v10 KEY] Velocity chuẩn hóa theo tốc độ trung bình của toàn chuỗi.
    Nếu người đi nhanh gấp đôi → tốc độ tuyệt đối tăng đôi → feature bị shift.
    Chuẩn hóa: vel / (median_speed + eps) → bất biến với tốc độ thực hiện.
    """
    vel = np.zeros_like(seq, dtype=np.float32)
    vel[1:] = seq[1:] - seq[:-1]
    speeds = np.linalg.norm(vel, axis=1)  # [T]
    median_speed = float(np.median(speeds[speeds > 1e-6])) if (speeds > 1e-6).any() else 1.0
    return (vel / (median_speed + 1e-8)).astype(np.float32)

def compute_relative_joint_positions(seq: np.ndarray) -> np.ndarray:
    """Joint positions relative to hip center."""
    seq_tvc, nj, cd = _to_tvc(seq)
    hip_joints = [i for i in [8, 11, 9, 12] if i < nj]
    if not hip_joints: return seq
    hip = seq_tvc[:, hip_joints, :cd].mean(axis=1, keepdims=True)  # [T, 1, C]
    rel = seq_tvc[:, :, :cd] - hip
    return _from_tvc(np.concatenate([rel, seq_tvc[:, :, cd:]], axis=2))

def augment_features(seq: np.ndarray) -> np.ndarray:
    """
    [v10] 7 nhóm feature — ưu tiên speed-invariant & domain-robust.
    
    1. coords: vị trí khớp (đã normalize skeleton)
    2. rel_joints: vị trí tương đối với hip (ổn định hơn absolute)
    3. vel_norm: velocity chuẩn hóa theo tốc độ — KEY FIX cho T-shift
    4. acc: gia tốc (temporal pattern)
    5. bone_angles: hướng của từng xương
    6. inter_dists: khoảng cách giữa joint quan trọng
    7. motion_energy: năng lượng chuyển động theo từng joint
    """
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim != 2: seq = seq.reshape(seq.shape[0], -1)

    coords = seq
    rel_joints = compute_relative_joint_positions(seq)
    vel_norm = compute_speed_normalized_velocity(seq)

    acc = np.zeros_like(seq, dtype=np.float32)
    if seq.shape[0] >= 3:
        vel_raw = np.zeros_like(seq)
        vel_raw[1:] = seq[1:] - seq[:-1]
        acc[2:] = vel_raw[2:] - vel_raw[1:-1]

    bone_angles = compute_bone_angles(seq)
    inter_dists = compute_inter_joint_distances(seq)

    # [v10] Motion energy: rolling std của vel theo window=5 → độ "hỗn loạn" chuyển động
    vel_abs = np.abs(vel_norm)
    win = 5
    motion_energy = np.zeros((seq.shape[0], seq.shape[1]), dtype=np.float32)
    for t in range(seq.shape[0]):
        start = max(0, t - win // 2)
        end = min(seq.shape[0], t + win // 2 + 1)
        motion_energy[t] = vel_abs[start:end].mean(axis=0)

    parts = [coords, rel_joints, vel_norm, acc]
    if bone_angles.shape[1] > 0: parts.append(bone_angles)
    if inter_dists.shape[1] > 0: parts.append(inter_dists)
    parts.append(motion_energy)

    return np.concatenate(parts, axis=-1).astype(np.float32)

def window_features(poses, target_t=64):
    poses = np.asarray(poses, dtype=np.float32)
    if poses.ndim != 3 or poses.shape[1:] != (17, 3) or len(poses) == 0:
        raise ValueError("Expected a nonempty (frames, 17, 3) pose window.")
    if not np.isfinite(poses).all():
        raise ValueError("Non-finite keypoint in pose window.")
    seq = normalize_skeleton(poses.reshape(len(poses), 51))
    seq = filter_valid_frames(seq, is_train=False)
    seq = smooth_sequence(seq, window=3)
    return augment_features(resample_to_t(seq, target_t))
