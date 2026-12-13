"""
보고서용 그림을 results/ 의 결과 파일로부터 만든다 (영상은 쓰지 않음, 학습도 다시 하지 않음).
실행: python scripts/make_figures.py   → results/figures/*.png
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from motion_utils import ROOT, load_npz
from p1_4_normalize_facing import facing_angle

R = ROOT / "results"
OUT = R / "figures"
OUT.mkdir(parents=True, exist_ok=True)
ACT = ["jumpingjacks", "overheadextensions", "squat"]
SHORT = {"jumpingjacks": "JJ", "overheadextensions": "OE", "squat": "SQ", "stand": "ST"}
COL = {"jumpingjacks": "#E4572E", "overheadextensions": "#2E86AB", "squat": "#5FAD56", "stand": "#999999"}


def cm_from(per_video_csv, classes):
    df = pd.read_csv(per_video_csv)
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for _, r in df.iterrows():
        i = classes.index(r["class"])
        for j, c in enumerate(classes):
            cm[i, j] += int(r.get(f"n_pred_{c}", 0))
    return cm


def draw_cm(ax, cm, classes, title):
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(classes)), [SHORT[c] for c in classes])
    ax.set_yticks(range(len(classes)), [SHORT[c] for c in classes])
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    acc = np.trace(cm) / max(cm.sum(), 1)
    ax.set_title(f"{title}\nwindow acc {acc:.1%}", fontsize=9)


def acc_of(summary):
    t = Path(summary).read_text(encoding="utf-8")
    m = re.search(r"window accuracy: ([0-9.]+)", t)
    return float(m.group(1)) if m else np.nan


def demo_of(summary):
    t = Path(summary).read_text(encoding="utf-8")
    a = re.search(r"동작 3클래스 구간: ([0-9.]+)", t) or re.search(r"클래스 구간 프레임 정확도: ([0-9.]+)", t)
    s = re.search(r"stand로 예측한 비율: ([0-9.]+)", t)
    return (float(a.group(1)) if a else np.nan, float(s.group(1)) if s else 0.0)


def fig_facing():
    rows = []
    for p in sorted((ROOT / "data" / "raw_keypoints").glob("*/*.npz")):
        seq, *_ = load_npz(p)
        rows.append((p.parent.name, p.stem, facing_angle(seq)))
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
    for k, (c, n, a) in enumerate(rows):
        ax.scatter(a, k, color=COL[c], s=50, zorder=3)
        ax.text(a + 6, k, n, va="center", fontsize=7)
    for x, lab in [(-165, "front"), (-95, "left side"), (90, "right side"), (125, "45°")]:
        ax.axvline(x, color="#ddd", lw=6, zorder=0)
        ax.text(x, len(rows) - 0.2, lab, ha="center", fontsize=8, color="#666")
    ax.set_yticks([])
    ax.set_xlim(-200, 230)
    ax.set_xlabel("body facing angle before normalization (deg, hip vector in x-z plane)")
    ax.set_title("Training videos by camera direction: front views are mostly jumping jacks,\n"
                 "left-side views are only squat_2 and overheadextensions_1", fontsize=9)
    for c in ACT:
        ax.scatter([], [], color=COL[c], label=c)
    ax.legend(fontsize=7, loc="center")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_facing_angles.png")


def fig_features():
    q = pd.read_csv(R / "data_quality.csv")
    feats = [("knee_range_deg", "knee angle range (°)"), ("shoulder_range_deg", "shoulder abduction range (°)"),
             ("wrist_above_head_%", "wrist above nose (% frames)")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), dpi=150)
    for ax, (f, lab) in zip(axes, feats):
        ax.bar(range(len(q)), q[f], color=[COL[c] for c in q["class"]])
        ax.set_xticks(range(len(q)), [v.replace("overheadextensions", "OE").replace("jumpingjacks", "JJ")
                                      .replace("squat", "SQ") for v in q["video"]], rotation=70, fontsize=7)
        ax.set_title(lab, fontsize=9)
    fig.suptitle("Each label has its own body-part signature (training videos)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_class_signatures.png")


def fig_cms():
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9), dpi=150)
    for ax, (d, t) in zip(axes, [("loo_mlp_raw_keypoints", "Exp1 LOO · raw"),
                                 ("loo_mlp_facing_norm", "Exp2 LOO · facing-normalized"),
                                 ("test_mlp_raw_keypoints", "Test · raw"),
                                 ("test_mlp_facing_norm", "Test · facing-normalized (final)")]):
        draw_cm(ax, cm_from(R / d / "per_video.csv", ACT), ACT, t)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_confusion_3class.png")

    cls = ACT + ["stand"]
    pairs = [(d, t) for d, t in [("loo_mlp_facing_norm_stand", "Exp3 LOO · +stand"),
                                 ("test_mlp_facing_norm_stand", "Exp3 Test · +stand"),
                                 ("loo_mlp_facing_norm_stand_posvel", "Exp4 LOO · +stand +velocity"),
                                 ("test_mlp_facing_norm_stand_posvel", "Exp4 Test · +stand +velocity")]
             if (R / d / "per_video.csv").exists()]
    fig, axes = plt.subplots(1, len(pairs), figsize=(4 * len(pairs), 4.2), dpi=150)
    for ax, (d, t) in zip(np.atleast_1d(axes), pairs):
        draw_cm(ax, cm_from(R / d / "per_video.csv", cls), cls, t)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_confusion_stand.png")


def fig_per_video():
    a = pd.read_csv(R / "loo_mlp_raw_keypoints" / "per_video.csv")
    b = pd.read_csv(R / "loo_mlp_facing_norm" / "per_video.csv")
    acc = lambda s: float(str(s).split("±")[0])
    x = np.arange(len(a))
    fig, ax = plt.subplots(figsize=(11, 3.4), dpi=150)
    ax.bar(x - 0.2, a["window_acc"].map(acc), 0.4, label="Exp1 raw", color="#bbb")
    ax.bar(x + 0.2, b["window_acc"].map(acc), 0.4, label="Exp2 facing-normalized", color="#2E86AB")
    ax.set_xticks(x, a["name"], rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("LOO window accuracy")
    ax.legend(fontsize=8)
    ax.set_title("Leave-one-video-out: the three failures (squat_front, squat_2, OE_1) disappear after facing normalization", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_loo_per_video.png")

    names = {"test_mlp_raw_keypoints": "raw", "test_mlp_facing_norm": "Exp2 norm (final)",
             "test_mlp_facing_norm_stand": "Exp3 +stand", "test_mlp_facing_norm_stand_posvel": "Exp4 +vel"}
    dfs = {k: pd.read_csv(R / k / "per_video.csv") for k in names if (R / k / "per_video.csv").exists()}
    base = dfs["test_mlp_raw_keypoints"]["name"].tolist()
    x = np.arange(len(base))
    w = 0.8 / len(dfs)
    fig, ax = plt.subplots(figsize=(11, 3.6), dpi=150)
    for k, (key, df) in enumerate(dfs.items()):
        df = df.set_index("name")
        ax.bar(x + (k - (len(dfs) - 1) / 2) * w, [acc(df.loc[n, "window_acc"]) for n in base], w, label=names[key])
    ax.set_xticks(x, base, rotation=40, ha="right", fontsize=7)
    ax.set_ylabel("test window accuracy")
    ax.legend(fontsize=7, ncol=4)
    ax.set_title("Unseen test videos (new place, clothes, day; back view not in training)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig6_test_per_video.png")


def fig_summary():
    rows = [("Exp1\nraw", R / "loo_mlp_raw_keypoints", R / "test_mlp_raw_keypoints", None),
            ("Exp2\nfacing norm", R / "loo_mlp_facing_norm", R / "test_mlp_facing_norm", R / "demo" / "demo_01_facing_norm_summary.txt"),
            ("Exp3\n+stand", R / "loo_mlp_facing_norm_stand", R / "test_mlp_facing_norm_stand", R / "demo" / "demo_01_facing_norm_stand_summary.txt"),
            ("Exp4\n+velocity", R / "loo_mlp_facing_norm_stand_posvel", R / "test_mlp_facing_norm_stand_posvel",
             R / "demo" / "demo_01_facing_norm_stand_posvel_summary.txt")]
    labels, vals = [], []
    for lab, loo, test, demo in rows:
        if not (loo / "summary.txt").exists():
            continue
        da, ds = demo_of(demo) if demo and demo.exists() else (np.nan, np.nan)
        labels.append(lab)
        vals.append([acc_of(loo / "summary.txt"), acc_of(test / "summary.txt"), da, ds])
    g = R / "exp5_gate" / "summary.txt"
    if g.exists():
        t = g.read_text(encoding="utf-8")
        m = re.search(r"게이트\s+데모 동작 구간 ([0-9.]+) · stand 구간 ([0-9.]+)", t)
        if m:
            labels.append("Exp5\nExp2+gate")
            vals.append([np.nan, np.nan, float(m.group(1)), float(m.group(2))])
    vals = np.array(vals)
    mets = ["LOO window acc", "test window acc", "demo: action segments", "demo: stand → stand"]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=150)
    for k, m in enumerate(mets):
        ax.bar(x + (k - 1.5) * 0.2, vals[:, k], 0.2, label=m)
        for xi, v in zip(x, vals[:, k]):
            if not np.isnan(v):
                ax.text(xi + (k - 1.5) * 0.2, v + 0.01, f"{v:.0%}", ha="center", fontsize=6)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    ax.set_title("Experiment summary (Exp3·4 LOO/test include the stand class, so they are 4-class numbers)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig7_experiment_summary.png")
    pd.DataFrame(vals, index=[l.replace("\n", " ") for l in labels], columns=mets).round(3).to_csv(
        OUT / "experiment_summary.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    for f in (fig_facing, fig_features, fig_cms, fig_per_video, fig_summary):
        f()
        print("ok:", f.__name__)
    print("저장:", OUT.relative_to(ROOT))
