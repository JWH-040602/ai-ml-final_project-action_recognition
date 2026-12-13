"""
실험 2용 전처리: 몸이 카메라를 바라보는 방향(facing)을 모든 영상에서 같게 맞춘다.

MediaPipe world 좌표는 '카메라 기준'이라, 같은 스쿼트라도 정면·측면에서 숫자가 완전히 다르다.
LOO 실험에서 정면 스쿼트가 점핑잭으로(학습 데이터의 정면 영상은 대부분 점핑잭),
왼쪽을 보는 측면 영상 두 개(squat_2, overheadextensions_1)가 서로의 클래스로 틀렸다.
→ 영상마다 '왼쪽 엉덩이(23)→오른쪽 엉덩이(24)' 벡터의 수평(xz) 방향 중앙값을 구해,
  그 방향이 +x 축이 되도록 몸 전체를 세로축(y)으로 회전한다. 크기·좌우는 바뀌지 않는다(순수 회전).

실행 (final_project_har 폴더에서):
  python scripts/p1_4_normalize_facing.py                   # raw_keypoints → data/facing_norm
  python scripts/p1_4_normalize_facing.py --src test_keypoints --dst test_facing_norm
"""
import argparse

import numpy as np

from motion_utils import ROOT, load_npz


def facing_angle(seq):
    """영상 전체의 몸 방향(도). 엉덩이 벡터의 xz 방향 중앙값."""
    h = seq[:, 24] - seq[:, 23]
    return float(np.degrees(np.median(np.unwrap(np.arctan2(h[:, 2], h[:, 0])))))


def rotate_y(seq, deg):
    """y축 기준 회전: (x, z) 평면에서 -deg 만큼 돌린다."""
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    out = seq.copy()
    x, z = seq[..., 0], seq[..., 2]
    out[..., 0] = c * x + s * z
    out[..., 2] = -s * x + c * z
    return out


def normalize(seq):
    ang = facing_angle(seq)
    return rotate_y(seq, ang), ang


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="raw_keypoints")
    ap.add_argument("--dst", default="facing_norm")
    args = ap.parse_args()

    files = sorted((ROOT / "data" / args.src).glob("*/*.npz"))
    if not files:
        raise SystemExit(f"키포인트가 없습니다: data/{args.src}")
    print(f"{'video':30s} {'before°':>8s} {'after°':>7s}")
    for f in files:
        seq, _, _, _ = load_npz(f)
        out, ang = normalize(seq)
        dst = ROOT / "data" / args.dst / f.parent.name / f"{f.stem}.npy"
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.save(dst, out.astype(np.float32))
        print(f"{f.stem:30s} {ang:8.0f} {facing_angle(out):7.0f}")
    print(f"\n저장: data/{args.dst}/<클래스>/*.npy  (p2·p4가 .npy를 그대로 읽음)")


if __name__ == "__main__":
    main()
