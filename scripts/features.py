"""
모델 입력 특징.
  pos    : 관절 좌표 그대로 (30, 99)                       ← 베이스라인
  posvel : 좌표 + 프레임 간 속도 (30, 198)                  ← 실험 4
           속도 = (x_t - x_{t-1}) × fps (m/s 단위로 맞춰 좌표와 크기를 비슷하게), 첫 프레임 속도는 0
"""
import numpy as np

FPS = 30.0
DIM = {"pos": 99, "posvel": 198}


def to_features(w, kind="pos"):
    """w: (N, 30, 99) → (N, 30, DIM[kind])"""
    if kind == "pos":
        return w
    if kind == "posvel":
        vel = np.diff(w, axis=1, prepend=w[:, :1]) * FPS
        return np.concatenate([w, vel], axis=2).astype(np.float32)
    raise ValueError(kind)
