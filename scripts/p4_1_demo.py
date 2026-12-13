"""
데모 연속 영상에 행동 라벨·확신도를 표시한다.

1) data/demo_keypoints/<이름>.npz 를 30프레임 창(stride 기본 5)으로 나누고
2) 창마다 몸 방향을 따로 정규화한다 (연속 영상은 중간에 몸을 돌리므로 영상 전체 한 번이 아니라 창 단위)
3) 최종 모델(checkpoints/final_mlp_facing_norm.pth)로 예측해, 각 프레임을 덮는 창들의 확률을 평균한다
4) 결과: results/demo/<이름>_predictions.csv, <이름>_timeline.png, <이름>_summary.txt
   --video 를 주면 원본 영상 위에 라벨·확신도를 그린 mp4 를 만든다 (노트북에서만 실행, 영상은 레포에 올리지 않음)

정답 구간 파일(선택): data/demo_labels.csv  (start_s,end_s,label)
  label 은 jumpingjacks / overheadextensions / squat / stand / transition 중 하나.
  stand·transition 은 정의한 클래스가 아니므로 정확도 계산에서 빼고 그림에만 표시한다.

실행 (final_project_har 폴더에서):
  python scripts/p4_1_demo.py
  python scripts/p4_1_demo.py --video --start 0 --end 180      # 라벨 영상 만들기 (3분 이내로 자르기)
  python scripts/p4_1_demo.py --unknown 0.8                     # 확신도 0.8 미만은 'uncertain' 으로 표시
  python scripts/p4_1_demo.py --data facing_norm_stand          # 실험 3: stand 클래스가 있는 4클래스 모델
  python scripts/p4_1_demo.py --data facing_norm_stand --feature posvel   # 실험 4: 좌표+속도 입력
"""
import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from motion_utils import load_npz                      # noqa: E402
from p1_4_normalize_facing import normalize            # noqa: E402
from p3_train_mlp import ActionMLP                     # noqa: E402
from features import to_features, DIM                  # noqa: E402

SEQ = 30
CLASSES = ["jumpingjacks", "overheadextensions", "squat"]          # --data 폴더에서 다시 읽음 (알파벳순 = 학습 라벨 순서)
COLORS = {"jumpingjacks": "#E4572E", "overheadextensions": "#2E86AB", "squat": "#5FAD56",
          "stand": "#BBBBBB", "transition": "#888888", "uncertain": "#999999", "none": "#FFFFFF"}


def load_gt(path, n_frames, fps):
    gt = np.array(["none"] * n_frames, dtype=object)
    if not path.exists():
        return gt, False
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        a, b = int(float(r["start_s"]) * fps), int(float(r["end_s"]) * fps)
        gt[a:b] = r["label"].strip()
    return gt, True


def predict_frames(seq, frames, n_frames, model, stride, feature="pos"):
    T = len(seq)
    acc = np.zeros((n_frames, len(CLASSES)))
    cnt = np.zeros(n_frames)
    for s in range(0, T - SEQ + 1, stride):
        win, _ = normalize(seq[s:s + SEQ])                       # 창 단위 방향 정규화
        x = torch.tensor(to_features(win.reshape(1, SEQ, 99).astype(np.float32), feature), dtype=torch.float32)
        with torch.no_grad():
            p = torch.softmax(model(x), 1)[0].numpy()
        idx = frames[s:s + SEQ]                                  # 원본 프레임 번호
        acc[idx] += p
        cnt[idx] += 1
    probs = np.full((n_frames, len(CLASSES)), np.nan)
    ok = cnt > 0
    probs[ok] = acc[ok] / cnt[ok, None]
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="demo_01")
    ap.add_argument("--data", default="facing_norm", help="학습에 쓴 data/ 폴더 (클래스 목록과 모델 파일을 정함)")
    ap.add_argument("--model", default=None, help="기본: checkpoints/final_mlp_<data>[_<feature>].pth")
    ap.add_argument("--feature", choices=list(DIM), default="pos")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--unknown", type=float, default=None, help="이 확신도 미만이면 uncertain 으로 표시")
    ap.add_argument("--video", action="store_true", help="라벨을 그린 mp4 생성")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    args = ap.parse_args()

    global CLASSES
    CLASSES = sorted(p.name for p in (ROOT / "data" / args.data).iterdir() if p.is_dir())
    suffix = "" if args.feature == "pos" else f"_{args.feature}"
    args.model = args.model or f"checkpoints/final_mlp_{args.data}{suffix}.pth"
    print("classes:", CLASSES, " model:", args.model)
    seq, vis, frames, info = load_npz(ROOT / "data" / "demo_keypoints" / f"{args.name}.npz")
    fps = info.get("fps", 30.0)
    n_frames = int(info.get("n_frames", frames.max() + 1))
    model = ActionMLP(input_size=30 * DIM[args.feature], num_classes=len(CLASSES))
    model.load_state_dict(torch.load(ROOT / args.model, map_location="cpu", weights_only=True))
    model.eval()

    probs = predict_frames(seq, frames, n_frames, model, args.stride, args.feature)
    has = ~np.isnan(probs[:, 0])
    pred = np.array(["none"] * n_frames, dtype=object)
    conf = np.zeros(n_frames)
    pred[has] = np.array(CLASSES)[np.nanargmax(probs[has], 1)]
    conf[has] = np.nanmax(probs[has], 1)
    if args.unknown is not None:
        pred[has & (conf < args.unknown)] = "uncertain"
    gt, has_gt = load_gt(ROOT / "data" / "demo_labels.csv", n_frames, fps)

    out = ROOT / "results" / "demo"
    out.mkdir(parents=True, exist_ok=True)
    tag = args.name + f"_{args.data}{suffix}" + (f"_unk{args.unknown}" if args.unknown else "")
    t = np.arange(n_frames) / fps

    with open(out / f"{tag}_predictions.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "pred", "conf", *[f"p_{c}" for c in CLASSES], "gt"])
        for i in range(n_frames):
            w.writerow([i, round(t[i], 2), pred[i], round(conf[i], 3),
                        *[round(x, 3) if has[i] else "" for x in probs[i]], gt[i]])

    # 요약: 정답 구간이 있으면 클래스 구간 정확도, 구간별 결과
    lines = [f"demo={args.name}  frames={n_frames}  fps={fps}  stride={args.stride}  unknown={args.unknown}",
             f"검출 프레임 {has.sum()}/{n_frames}"]
    if has_gt:
        m = has & np.isin(gt, CLASSES)
        lines.append(f"정의한 클래스 구간 프레임 정확도: {(pred[m] == gt[m]).mean():.3f}  ({(pred[m] == gt[m]).sum()}/{m.sum()})")
        act = has & np.isin(gt, ["jumpingjacks", "overheadextensions", "squat"])
        lines.append(f"  그중 동작 3클래스 구간: {(pred[act] == gt[act]).mean():.3f}  ({(pred[act] == gt[act]).sum()}/{act.sum()})")
        st = has & (gt == "stand")
        if st.any():
            lines.append(f"  stand 구간에서 stand로 예측한 비율: {(pred[st] == 'stand').mean():.3f}  ({(pred[st] == 'stand').sum()}/{st.sum()})")
        lines.append("\n구간별 (정답 → 가장 많이 나온 예측, 비율, 평균 확신도):")
        for r in csv.DictReader(open(ROOT / "data" / "demo_labels.csv", encoding="utf-8-sig")):
            a, b = int(float(r["start_s"]) * fps), int(float(r["end_s"]) * fps)
            seg = [p for p in pred[a:b] if p != "none"]
            if not seg:
                continue
            vals, cnts = np.unique(seg, return_counts=True)
            top = vals[cnts.argmax()]
            mark = "" if r["label"] not in CLASSES else ("  OK" if top == r["label"] else "  <-- 틀림")
            lines.append(f"  {r['start_s']:>6}–{r['end_s']:<6}s {r['label']:20s} → {top:20s} "
                         f"{cnts.max() / len(seg):.0%}  conf={conf[a:b][has[a:b]].mean():.2f}{mark}")
    else:
        lines.append("data/demo_labels.csv 가 없어 정확도는 계산하지 않음")
    (out / f"{tag}_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    # 타임라인 그림
    fig, axes = plt.subplots(3 if has_gt else 2, 1, figsize=(14, 5 if has_gt else 4), dpi=130, sharex=True,
                             gridspec_kw={"height_ratios": [3, 0.6, 0.6] if has_gt else [3, 0.6]})
    for i, c in enumerate(CLASSES):
        axes[0].plot(t, probs[:, i], color=COLORS[c], label=c, lw=1.2)
    if args.unknown:
        axes[0].axhline(args.unknown, color="k", ls="--", lw=0.8)
    axes[0].set_ylabel("probability")
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].legend(loc="upper right", ncol=3, fontsize=8)

    def band(ax, labels, title):
        for i in range(n_frames):
            ax.axvspan(t[i], t[i] + 1 / fps, color=COLORS.get(labels[i], "#FFFFFF"), lw=0)
        ax.set_yticks([])
        ax.set_ylabel(title, rotation=0, ha="right", va="center")
    band(axes[1], pred, "predicted")
    if has_gt:
        band(axes[2], gt, "ground truth")
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(out / f"{tag}_timeline.png")
    print(f"\n저장: results/demo/{tag}_predictions.csv, _timeline.png, _summary.txt")

    if args.video:
        make_video(args, pred, conf, gt, has_gt, fps, n_frames, out / f"{tag}_labeled.mp4")


def make_video(args, pred, conf, gt, has_gt, fps, n_frames, path):
    src = ROOT / "data" / "demo_videos" / f"{args.name}.mp4"
    cap = cv2.VideoCapture(str(src))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    a = int(args.start * fps)
    b = min(n_frames, int(args.end * fps)) if args.end else n_frames
    tmp = path.with_suffix(".tmp.mp4")
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)

    def bgr(hexc):
        h = hexc.lstrip("#")
        return tuple(int(h[i:i + 2], 16) for i in (4, 2, 0))

    for i in range(a, b):
        ok, frame = cap.read()
        if not ok:
            break
        p = pred[i]
        wrong = has_gt and gt[i] in CLASSES and p in CLASSES and p != gt[i]
        cv2.rectangle(frame, (0, 0), (W, 230), (0, 0, 0), -1)
        cv2.putText(frame, p if p != "none" else "no prediction", (30, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.2, bgr(COLORS.get(p, "#FFFFFF")), 5, cv2.LINE_AA)
        if p != "none":
            cv2.rectangle(frame, (30, 115), (30 + int((W - 60) * conf[i]), 150), bgr(COLORS.get(p, "#FFFFFF")), -1)
            cv2.rectangle(frame, (30, 115), (W - 30, 150), (255, 255, 255), 2)
            cv2.putText(frame, f"confidence {conf[i]:.2f}", (30, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3, cv2.LINE_AA)
        if has_gt and gt[i] != "none":
            txt = f"true: {gt[i]}" + ("   WRONG" if wrong else "")
            cv2.putText(frame, txt, (30, H - 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                        (0, 0, 255) if wrong else (255, 255, 255), 4, cv2.LINE_AA)
        if wrong:
            cv2.rectangle(frame, (0, 0), (W - 1, H - 1), (0, 0, 255), 18)
        if i - a < 3 * fps:      # 처음 3초: 클래스 이름 자막
            cv2.putText(frame, "classes: " + " / ".join(CLASSES), (30, 290),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3, cv2.LINE_AA)
        vw.write(frame)
    cap.release()
    vw.release()
    ff = shutil.which("ffmpeg")
    if ff:   # 어디서나 재생되도록 H.264 로 다시 인코딩
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-preset", "veryfast",
                        "-pix_fmt", "yuv420p", str(path)], check=False)
    if path.exists():
        tmp.unlink(missing_ok=True)
    else:
        tmp.rename(path)
    print(f"라벨 영상 저장: {path.relative_to(ROOT)}  ({(b - a) / fps:.1f}초)")


if __name__ == "__main__":
    main()
