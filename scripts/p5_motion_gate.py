"""
실험 5: 학습 없이 '움직임이 작으면 stand' 규칙(게이트)을 실험 2 모델 위에 얹어 본다.

진단(실험 3·4): stand 클래스를 학습시키면 동작 시퀀스까지 stand로 부른다.
가설: 정지 여부는 학습이 아니라 움직임 크기 규칙으로 가르면, 동작 분류(실험 2)를 해치지 않고 stand만 잡을 수 있다.
바꾼 것: 프레임 움직임 점수(가장 많이 움직인 관절 8개의 평균 속도, 15프레임 이동평균) < 임계값 이면 stand.
         임계값은 '학습 데이터'의 stand 조각 vs 동작 프레임으로만 정한다(Youden J 최대). 데모 정답은 평가에만 사용.
입력: results/demo/demo_01_facing_norm_predictions.csv (실험 2 데모 예측; p4_1_demo.py --data facing_norm 실행 결과)
실행: python scripts/p5_motion_gate.py      → results/exp5_gate/summary.txt, motion_hist.png
"""
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from motion_utils import ROOT, load_npz
from p1_5_relabel_idle import motion_score

ACT = ["jumpingjacks", "overheadextensions", "squat"]


def main():
    out = ROOT / "results" / "exp5_gate"
    out.mkdir(parents=True, exist_ok=True)
    d = ROOT / "data" / "facing_norm_stand"
    st = np.concatenate([motion_score(np.load(p)) for p in (d / "stand").glob("*.npy")])
    ac = np.concatenate([motion_score(np.load(p)) for c in ACT for p in (d / c).glob("*.npy")])
    cands = np.linspace(0.002, 0.03, 57)
    j = [(st < t).mean() - (ac < t).mean() for t in cands]
    thr = float(cands[int(np.argmax(j))])

    seq, _, frames, info = load_npz(ROOT / "data" / "demo_keypoints" / "demo_01.npz")
    m = np.full(int(info["n_frames"]), np.inf)
    m[frames] = motion_score(seq)
    rows = list(csv.DictReader(open(ROOT / "results" / "demo" / "demo_01_facing_norm_predictions.csv", encoding="utf-8-sig")))
    pred = np.array([r["pred"] for r in rows], dtype=object)
    gt = np.array([r["gt"] for r in rows], dtype=object)
    gated = pred.copy()
    gated[m < thr] = "stand"
    act, sd = np.isin(gt, ACT), gt == "stand"

    lines = [f"임계값(학습 데이터 기준) = {thr:.4f} m/frame",
             f"  학습 stand 조각 중 정지 판정 {(st < thr).mean():.1%}, 학습 동작 프레임 중 정지 판정 {(ac < thr).mean():.1%}", ""]
    for name, p in [("실험 2", pred), ("실험 2 + 게이트", gated)]:
        lines.append(f"{name:14s} 데모 동작 구간 {np.mean(p[act] == gt[act]):.3f} · stand 구간 {np.mean(p[sd] == 'stand'):.3f}"
                     f" · 동작+stand {np.mean(p[act | sd] == gt[act | sd]):.3f}")
    lines.append("데모 동작 구간에서 게이트가 잘못 켜진 비율: " +
                 ", ".join(f"{c} {np.mean(m[gt == c] < thr):.1%}" for c in ACT))
    lines.append("테스트 영상(동작만 있음) 프레임 중 정지 판정 비율:")
    for p in sorted((ROOT / "data" / "test_facing_norm").glob("*/*.npy")):
        lines.append(f"  {p.stem:32s} {(motion_score(np.load(p)) < thr).mean():.0%}")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)

    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    bins = np.linspace(0, 0.08, 81)
    ax.hist(ac, bins, alpha=0.6, density=True, label="action frames (train)", color="#2E86AB")
    ax.hist(st, bins, alpha=0.6, density=True, label="stand pieces (train)", color="#999999")
    ax.axvline(thr, color="k", ls="--", lw=1, label=f"threshold {thr:.4f}")
    ax.set_xlabel("motion score (m/frame, top-8 joints, 15-frame avg)")
    ax.set_ylabel("density")
    ax.legend(fontsize=8)
    ax.set_title("Exp5: stillness overlaps between standing and pauses inside exercises", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "motion_hist.png")


if __name__ == "__main__":
    main()
