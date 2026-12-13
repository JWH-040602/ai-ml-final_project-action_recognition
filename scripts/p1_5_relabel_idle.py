"""
실험 3용 데이터: 영상 앞·뒤의 '가만히 서 있는' 구간을 동작 라벨에서 떼어 내 stand 클래스로 만든다.

진단: 데모에서 서 있는 구간이 78~97% 점핑잭으로, 확신도 0.91~0.98로 예측됐다.
      본인이 찍은 학습 영상은 시작 전·끝난 후에 서 있는 시간이 2~5초씩 있는데(점핑잭 영상은 전체의 61~68%),
      이 프레임들이 동작 라벨(특히 jumpingjacks)로 학습되고 있었다.
바꾼 것: 영상 처음 1.5초 안에서 시작하는 정지 구간과 마지막 1.5초 안에서 끝나는 정지 구간(각 30프레임 이상)을 잘라 stand/<원본>__start.npy, __end.npy 로 옮기고,
         남은 부분만 원래 클래스로 둔다. 정지 여부는 영상 화면이 아니라 키포인트 움직임으로 자동 판단한다.
         (가장 많이 움직인 관절 8개의 평균 속도, 15프레임 이동평균 < 그 영상 90백분위 속도의 20%)
         영상 중간의 짧은 멈춤은 동작의 일부(반복 사이 쉬는 순간)일 수 있어 건드리지 않는다.

실행 (final_project_har 폴더에서):
  python scripts/p1_5_relabel_idle.py                                         # facing_norm → facing_norm_stand
  python scripts/p1_5_relabel_idle.py --src test_facing_norm --dst test_facing_norm_stand
결과: results/idle_relabel_<dst>.csv (영상별로 잘라 낸 구간)
"""
import argparse
import csv

import numpy as np

from motion_utils import ROOT

MIN_LEN = 30          # 30프레임(1초) 이상 연속일 때만 정지 구간으로 본다
EDGE = 45             # 시작 후 / 끝나기 전 1.5초 안에 걸쳐 있어야 '앞·뒤' 정지로 본다


def motion_score(seq):
    sp = np.linalg.norm(np.diff(seq, axis=0), axis=2)
    sp = np.r_[sp[:1], sp]
    top = np.sort(sp, axis=1)[:, -8:].mean(1)        # 가장 많이 움직인 관절 8개 평균
    return np.convolve(top, np.ones(15) / 15, "same")


def runs_of(mask):
    out, st = [], None
    for i, v in enumerate(list(mask) + [False]):
        if v and st is None:
            st = i
        if not v and st is not None:
            out.append((st, i))
            st = None
    return out


def idle_edges(seq):
    """앞: 시작 1.5초 안에서 시작하는 30프레임 이상 정지 구간의 끝까지 / 뒤: 끝 1.5초 안에서 끝나는 정지 구간의 시작부터"""
    m = motion_score(seq)
    T = len(seq)
    runs = [(a, b) for a, b in runs_of(m < 0.2 * np.percentile(m, 90)) if b - a >= MIN_LEN]
    a = max([b for s, b in runs if s <= EDGE], default=0)
    b = min([s for s, e in runs if e >= T - EDGE], default=T)
    if b - a < MIN_LEN:            # 거의 전부 정지로 판단되면 자르지 않음 (안전장치)
        a, b = 0, T
    return a, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="facing_norm")
    ap.add_argument("--dst", default="facing_norm_stand")
    args = ap.parse_args()

    files = sorted((ROOT / "data" / args.src).glob("*/*.npy"))
    if not files:
        raise SystemExit(f"data/{args.src} 에 .npy가 없습니다. 먼저 p1_4_normalize_facing.py 실행")
    dst = ROOT / "data" / args.dst
    log = []
    for f in files:
        seq = np.load(f)
        a, b = idle_edges(seq)
        (dst / f.parent.name).mkdir(parents=True, exist_ok=True)
        (dst / "stand").mkdir(parents=True, exist_ok=True)
        np.save(dst / f.parent.name / f.name, seq[a:b])
        if a > 0:
            np.save(dst / "stand" / f"{f.stem}__start.npy", seq[:a])
        if b < len(seq):
            np.save(dst / "stand" / f"{f.stem}__end.npy", seq[b:])
        log.append([f.parent.name, f.stem, len(seq), a, len(seq) - b, b - a])
        print(f"{f.stem:32s} T={len(seq):4d}  앞 {a / 30:4.1f}s  뒤 {(len(seq) - b) / 30:4.1f}s 잘라 stand로 → 동작 {b - a}프레임")

    out = ROOT / "results" / f"idle_relabel_{args.dst}.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(["class", "video", "frames", "idle_start_frames", "idle_end_frames", "action_frames"])
        w.writerows(log)
    print(f"\n저장: data/{args.dst}/<클래스>/, data/{args.dst}/stand/, {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
