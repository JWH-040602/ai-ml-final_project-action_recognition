"""
키포인트 불러오기 · 품질 지표 · 후처리 함수 모음.
품질 지표와 후처리는 Assignment(p1_3_analyze_motion.py)에서 만든 것을 그대로 옮김.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


BONES = {
    "L upper arm": (11, 13), "L forearm": (13, 15),
    "R upper arm": (12, 14), "R forearm": (14, 16),
    "L thigh": (23, 25), "L shin": (25, 27),
    "R thigh": (24, 26), "R shin": (26, 28),
}
CHAIN = [
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
    (23, 25), (25, 27), (27, 29), (27, 31),
    (24, 26), (26, 28), (28, 30), (28, 32),
]


# ---------- 불러오기 ----------
def load_npz(path):
    """
    return: seq (T,33,3), vis (T,33), frames (T,) 원본 프레임 번호, info dict(fps, n_frames)
    T는 '검출된' 프레임 수. 검출 실패 프레임은 원본 p1처럼 빠져 있다.
    """
    z = np.load(path, allow_pickle=True)
    data = z["data"].astype(float)
    data = data[np.lexsort((data[:, 1], data[:, 0]))]      # frame → landmark 순 정렬
    T = len(data) // 33
    data = data[: T * 33].reshape(T, 33, 6)
    info = {k: float(z[k]) for k in ("fps", "n_frames") if k in z.files}
    return data[:, :, 2:5], data[:, :, 5], data[:, 0, 0].astype(int), info


# ---------- 품질 지표 (Assignment 02와 동일) ----------
def joint_speed(seq):
    return np.linalg.norm(np.diff(seq, axis=0), axis=2)


def jitter(seq):
    acc = seq[2:] - 2 * seq[1:-1] + seq[:-2]
    return float(np.linalg.norm(acc, axis=2).mean())


def bone_cv(seq):
    return float(np.mean([np.linalg.norm(seq[:, a] - seq[:, b], axis=1).std()
                          / np.linalg.norm(seq[:, a] - seq[:, b], axis=1).mean()
                          for a, b in BONES.values()]) * 100)


def joint_angle(seq, a, b, c):
    """관절 b에서 a-b-c가 이루는 각도(도). seq: (T,33,3)"""
    v1, v2 = seq[:, a] - seq[:, b], seq[:, c] - seq[:, b]
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-8)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


# ---------- 후처리 (Assignment 02 Bonus 파이프라인) ----------
def fix_low_visibility(seq, vis, thresh=0.5, window=31):
    med = median_filter(seq, size=(window, 1, 1), mode="nearest")
    out = seq.copy()
    low = vis < thresh
    out[low] = med[low]
    return out, low


def remove_spikes(seq, thresh=0.3):
    out = seq.copy()
    T = len(seq)
    sp = joint_speed(seq)
    bad = np.zeros((T, 33), dtype=bool)
    bad[1:] |= sp > thresh
    bad[:-1] |= sp > thresh
    t = np.arange(T)
    for j in range(33):
        ok = ~bad[:, j]
        if ok.sum() < 2:
            continue
        for c in range(3):
            out[~ok, j, c] = np.interp(t[~ok], t[ok], seq[ok, j, c])
    return out, bad


def fix_bone_lengths(seq):
    out = seq.copy()
    for p, c in CHAIN:
        vec = seq[:, c] - seq[:, p]
        length = np.linalg.norm(vec, axis=1, keepdims=True)
        out[:, c] = out[:, p] + vec / np.maximum(length, 1e-8) * np.median(length)
    return out


def smooth(seq, window=9, poly=2):
    if len(seq) < window:
        return seq
    return savgol_filter(seq, window_length=window, polyorder=poly, axis=0)


def bonus_pipeline(raw, vis):
    """가려진 관절 보정 → 튐 제거 → 뼈 길이 고정 → 스무딩 → 높이 보정"""
    from p1_2_post_processing import create_height_corrected_target  # 제공 후처리 (viser 필요)
    x, low = fix_low_visibility(raw, vis)
    x, bad = remove_spikes(x)
    x = fix_bone_lengths(x)
    x = smooth(x)
    return create_height_corrected_target(x), bad, low
