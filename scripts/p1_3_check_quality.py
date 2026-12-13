"""
추출한 키포인트의 품질을 영상별로 점검해 표로 저장한다 (영상 화면은 쓰지 않고 좌표만 사용).

실행 (final_project_har 폴더에서):
  python scripts/p1_3_check_quality.py           # data/raw_keypoints
  python scripts/p1_3_check_quality.py --test    # data/test_keypoints
결과: results/data_quality.csv (또는 data_quality_test.csv)

열 설명
  detected_%        사람을 찾은 프레임 비율 (100%가 아니면 그만큼 시간이 끊김)
  max_gap           연속으로 검출 실패한 최대 프레임 수
  windows           p2 기준(30프레임, stride 15) 생성되는 학습 시퀀스 수
  jitter            관절 가속도 평균 — 떨림 (Assignment 02 지표)
  spikes            한 프레임에 0.3 m 넘게 튄 관절 수 (Assignment 02 지표)
  bone_CV_%         팔·다리 뼈 길이 변동계수 — 클수록 뼈가 늘었다 줄었다 함
  lowvis_%          visibility < 0.5 인 관절 비율 (가려짐)
  wrist_lowvis_%    손목(15,16)만의 가려짐 비율 — 익스텐션에서 손이 머리 뒤로 갈 때
  ※ MediaPipe world 좌표는 엉덩이 중심이 항상 원점(0,0,0)이다. 그래서 '몸 전체가 내려감/점프'는
    좌표에 직접 나타나지 않고, 관절 사이의 상대 위치(각도·거리)로만 드러난다.
  hip_ankle_range_m   엉덩이-발목 높이차 변화 폭 — 스쿼트에서 커야 함
  knee_range_deg      무릎 각도 변화 폭 — 스쿼트에서 커야 함
  knee_min_deg        가장 많이 굽힌 무릎 각도 — 앉은 자세면 작게 나옴
  elbow_range_deg     팔꿈치 각도 변화 폭 — 익스텐션에서 커야 함
  shoulder_range_deg  어깨 벌림(엉덩이-어깨-팔꿈치) 각도 변화 폭 — 점핑잭에서 커야 함
  wrist_above_head_%  손목이 코보다 위에 있는 프레임 비율 — 익스텐션은 거의 100%
  wrist_range_m       어깨 기준 손목 높이 변화 폭
  ankle_spread_m      두 발목 간격 변화 폭 — 점핑잭에서 커야 함
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from motion_utils import ROOT, load_npz, jitter, joint_speed, bone_cv, joint_angle

SEQ_LENGTH, STRIDE = 30, 15


def rng(x):
    return float(np.percentile(x, 95) - np.percentile(x, 5))   # 튐에 덜 민감한 변화 폭


def check(path):
    seq, vis, frames, info = load_npz(path)
    n_frames = int(info.get("n_frames", frames.max() + 1 if len(frames) else 0))
    T = len(seq)
    gaps = np.diff(np.concatenate([[-1], frames, [n_frames]])) - 1
    shoulder_y = seq[:, [11, 12], 1].mean(1)
    # 좌우 중 더 많이 굽힌/벌린 쪽 (측면 영상에서 한쪽이 가려져도 잡히도록)
    knee = np.minimum(joint_angle(seq, 23, 25, 27), joint_angle(seq, 24, 26, 28))
    elbow = np.minimum(joint_angle(seq, 11, 13, 15), joint_angle(seq, 12, 14, 16))
    shoulder = np.maximum(joint_angle(seq, 23, 11, 13), joint_angle(seq, 24, 12, 14))
    return {
        "class": path.parent.name,
        "video": path.stem,
        "fps": info.get("fps", np.nan),
        "frames": n_frames,
        "detected_%": round(100 * T / max(n_frames, 1), 1),
        "max_gap": int(gaps.max()) if len(gaps) else 0,
        "windows": max(0, (T - SEQ_LENGTH) // STRIDE + 1),
        "jitter": round(jitter(seq), 4),
        "spikes": int((joint_speed(seq) > 0.3).sum()),
        "bone_CV_%": round(bone_cv(seq), 1),
        "lowvis_%": round(100 * float((vis < 0.5).mean()), 1),
        "wrist_lowvis_%": round(100 * float((vis[:, [15, 16]] < 0.5).mean()), 1),
        "hip_ankle_range_m": round(rng(seq[:, [23, 24], 1].mean(1) - seq[:, [27, 28], 1].mean(1)), 3),
        "knee_range_deg": round(rng(knee)),
        "knee_min_deg": round(float(np.percentile(knee, 5))),
        "elbow_range_deg": round(rng(elbow)),
        "shoulder_range_deg": round(rng(shoulder)),
        "wrist_above_head_%": round(100 * float((seq[:, [15, 16], 1].mean(1) > seq[:, 0, 1]).mean())),
        "wrist_range_m": round(rng(seq[:, [15, 16], 1].mean(1) - shoulder_y), 3),
        "ankle_spread_m": round(rng(np.linalg.norm(seq[:, 27] - seq[:, 28], axis=1)), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    kp_dir = ROOT / "data" / ("test_keypoints" if args.test else "raw_keypoints")
    files = sorted(kp_dir.glob("*/*.npz"))
    if not files:
        raise SystemExit(f"키포인트가 없습니다: {kp_dir}. 먼저 p1_1_extract_local.py 실행")

    df = pd.DataFrame([check(f) for f in files])
    out = ROOT / "results" / ("data_quality_test.csv" if args.test else "data_quality.csv")
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(df.to_string(index=False))
    print("\n클래스별 시퀀스 수:", df.groupby("class")["windows"].sum().to_dict())
    print(f"저장: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
