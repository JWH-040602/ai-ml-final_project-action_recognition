"""
베이스라인(및 이후 모델)을 영상 단위로 평가한다. 혼동 행렬·영상별 정확도를 저장한다.

두 가지 모드
  --mode val  : p2가 만든 공식 분할(시드 42)의 검증 영상 3개를 checkpoints/best_mlp.pth 로 평가
  --mode loo  : Leave-One-Video-Out. 영상 15개를 하나씩 빼고 나머지 14개로 새로 학습한 뒤
                빠진 영상을 평가. 모든 영상이 한 번씩 '처음 보는 영상'이 된다.
                (검증 영상 3개가 모두 본인·같은 장소라 생긴 낙관적 평가를 점검하기 위함)

실행 (final_project_har 폴더에서):
  python scripts/p3_2_evaluate.py --mode val
  python scripts/p3_2_evaluate.py --mode loo --seeds 0 1 2
  python scripts/p3_2_evaluate.py --mode loo --data facing_norm    # 방향 정규화 데이터로
  python scripts/p3_2_evaluate.py --mode test --data facing_norm --test-data test_facing_norm
                # 학습 영상 15개 전부로 학습 → 처음 보는 테스트 영상 평가, 시드 0 모델을 checkpoints/에 저장
결과: results/<tag>/confusion_matrix.png, per_video.csv, summary.txt
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p2_create_dataset import load_raw_keypoints, create_sequences, split_video_paths  # 제공 코드 재사용
from p3_train_mlp import ActionMLP, BATCH_SIZE, EPOCHS, LEARNING_RATE                     # 제공 베이스라인
from features import to_features, DIM                                                     # 입력 특징 (pos / posvel)

FEATURE = "pos"                                        # --feature 로 바꿈
MODELS = {"mlp": lambda n: ActionMLP(input_size=30 * DIM[FEATURE], num_classes=n)}   # 다음 실험 모델은 여기에 추가
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def list_videos(data_dir):
    class_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir())
    classes = [c.name for c in class_dirs]
    videos = []
    for i, c in enumerate(class_dirs):
        for p in sorted(list(c.glob("*.npz")) + list(c.glob("*.npy"))):
            videos.append({"class": c.name, "label": i, "name": p.stem, "path": p})
    return classes, videos


def windows(v):
    w = np.asarray(create_sequences(load_raw_keypoints(v["path"])), dtype=np.float32)
    if not len(w):
        return np.zeros((0, 30, DIM[FEATURE]), dtype=np.float32)
    return to_features(w, FEATURE)


def train(model_name, n_classes, X, y, seed):
    """p3_train_mlp.py와 같은 설정(Adam, lr, batch, epochs). 검증으로 에폭을 고르지 않고 마지막 에폭 사용."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MODELS[model_name](n_classes).to(DEVICE)
    loader = DataLoader(TensorDataset(torch.tensor(X), torch.tensor(y)),
                        batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
    return model


@torch.no_grad()
def predict(model, X):
    model.eval()
    return torch.softmax(model(torch.tensor(X).to(DEVICE)), dim=1).cpu().numpy()


def save_confusion(cm, classes, path, title):
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=150)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]}\n({norm[i, j]:.0%})", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xticks(range(len(classes)), classes, rotation=20)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def report(rows, cm, classes, out_dir, title):
    import csv
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "per_video.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    save_confusion(cm, classes, out_dir / "confusion_matrix.png", title)
    win_acc = np.trace(cm) / cm.sum()
    vid_acc = np.mean([r["video_pred"] == r["class"] for r in rows])
    lines = [title, f"window accuracy: {win_acc:.3f}  ({np.trace(cm)}/{cm.sum()})",
             f"video accuracy (평균 확률로 영상 1개당 1개 예측): {vid_acc:.3f}", "",
             "confusion matrix (행=정답, 열=예측, 윈도우 수):", "  " + str(classes)]
    lines += [f"  {c:>20s} {cm[i].tolist()}" for i, c in enumerate(classes)]
    lines += ["", "영상별:"]
    for r in rows:
        mark = "" if r["video_pred"] == r["class"] else "   <-- 틀림"
        lines.append(f"  {r['name']:28s} acc={r['window_acc']:<12} → {r['video_pred']}{mark}")
    text = "\n".join(lines)
    (out_dir / "summary.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\n저장: {out_dir.relative_to(ROOT)}")


def mode_val(classes, videos, args, out_dir):
    # p2와 같은 순서·같은 시드로 분할을 재현
    rng = np.random.default_rng(42)
    val = []
    for c in classes:
        paths = [v["path"] for v in videos if v["class"] == c]
        _, vp = split_video_paths(paths, rng)
        val += [v for v in videos if v["path"] in vp]
    with open(ROOT / "data" / "dataset" / "labels.json", encoding="utf-8") as f:
        assert list(json.load(f)) == classes, "labels.json과 클래스 순서가 다릅니다"
    model = MODELS["mlp"](len(classes)).to(DEVICE)
    model.load_state_dict(torch.load(ROOT / "checkpoints" / "best_mlp.pth", map_location=DEVICE, weights_only=True))
    cm = np.zeros((len(classes),) * 2, dtype=int)
    rows = []
    for v in val:
        p = predict(model, windows(v))
        pred = p.argmax(1)
        for t in pred:
            cm[v["label"], t] += 1
        rows.append(per_video_row(v, classes, [p]))
    report(rows, cm, classes, out_dir, "Baseline MLP · official val split (seed 42)")


def per_video_row(v, classes, probs_list):
    """probs_list: 시드별 (N, C) 확률"""
    accs = [(p.argmax(1) == v["label"]).mean() for p in probs_list]
    mean_p = np.mean([p.mean(0) for p in probs_list], axis=0)
    counts = np.bincount(np.concatenate([p.argmax(1) for p in probs_list]), minlength=len(classes))
    return {
        "class": v["class"], "name": v["name"], "windows": len(probs_list[0]),
        "window_acc": f"{np.mean(accs):.3f}" + (f"±{np.std(accs):.3f}" if len(accs) > 1 else ""),
        "video_pred": classes[int(mean_p.argmax())],
        **{f"p_{c}": round(float(mean_p[i]), 3) for i, c in enumerate(classes)},
        **{f"n_pred_{c}": int(counts[i]) for i, c in enumerate(classes)},
    }


def source_of(v):
    """stand 조각(<원본>__start/__end)은 원본 영상과 같은 그룹으로 묶는다 (LOO에서 같이 빠져야 누수가 없음)"""
    return v["name"].split("__")[0]


def mode_loo(classes, videos, args, out_dir):
    data = [windows(v) for v in videos]
    groups = sorted({source_of(v) for v in videos}, key=lambda g: [source_of(v) for v in videos].index(g))
    cm = np.zeros((len(classes),) * 2, dtype=int)
    rows = []
    for k, g in enumerate(groups):
        held = [i for i, v in enumerate(videos) if source_of(v) == g]
        keep = [i for i in range(len(videos)) if i not in held and len(data[i])]
        X = np.concatenate([data[i] for i in keep])
        y = np.concatenate([np.full(len(data[i]), videos[i]["label"]) for i in keep]).astype(np.int64)
        probs = {i: [] for i in held}
        for s in args.seeds:
            model = train(args.model, len(classes), X, y, s)
            for i in held:
                if len(data[i]):
                    probs[i].append(predict(model, data[i]))
        for i in held:
            if not probs[i]:
                continue
            for p in probs[i]:
                for t in p.argmax(1):
                    cm[videos[i]["label"], t] += 1
            rows.append(per_video_row(videos[i], classes, probs[i]))
            print(f"[{k + 1:2d}/{len(groups)}] {videos[i]['name']:32s} acc={rows[-1]['window_acc']}", flush=True)
    report(rows, cm, classes, out_dir,
           f"{args.model.upper()} · leave-one-video-out · data={args.data} · feature={FEATURE} · seeds={args.seeds}")


def mode_test(classes, videos, args, out_dir):
    test_classes, tests = list_videos(ROOT / "data" / args.test_data)
    assert set(test_classes) <= set(classes), f"학습에 없는 테스트 클래스: {set(test_classes) - set(classes)}"
    for v in tests:
        v["label"] = classes.index(v["class"])
    train_data = [windows(v) for v in videos]
    X = np.concatenate(train_data)
    y = np.concatenate([np.full(len(d), v["label"]) for d, v in zip(train_data, videos)]).astype(np.int64)
    test_data = [windows(v) for v in tests]
    keep = [k for k, d in enumerate(test_data) if len(d)]      # 30프레임보다 짧은 조각은 제외
    tests, test_data = [tests[k] for k in keep], [test_data[k] for k in keep]
    probs = {k: [] for k in range(len(tests))}
    for s in args.seeds:
        model = train(args.model, len(classes), X, y, s)
        if s == args.seeds[0]:
            suffix = "" if FEATURE == "pos" else f"_{FEATURE}"
            ckpt = ROOT / "checkpoints" / f"final_{args.model}_{args.data}{suffix}.pth"
            ckpt.parent.mkdir(exist_ok=True)
            torch.save(model.state_dict(), ckpt)
            print(f"모델 저장: {ckpt.relative_to(ROOT)} (seed {s}, 학습 영상 {len(videos)}개 전체)")
        for k, d in enumerate(test_data):
            probs[k].append(predict(model, d))
    cm = np.zeros((len(classes),) * 2, dtype=int)
    rows = []
    for k, v in enumerate(tests):
        for p in probs[k]:
            for t in p.argmax(1):
                cm[v["label"], t] += 1
        rows.append(per_video_row(v, classes, probs[k]))
    report(rows, cm, classes, out_dir,
           f"{args.model.upper()} · train={args.data}(15 videos) → test={args.test_data} · feature={FEATURE} · seeds={args.seeds}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["val", "loo", "test"], default="loo")
    ap.add_argument("--test-data", default="test_facing_norm", help="--mode test 에서 평가할 data/ 아래 폴더")
    ap.add_argument("--model", choices=list(MODELS), default="mlp")
    ap.add_argument("--data", default="raw_keypoints", help="data/ 아래 폴더 이름 (예: raw_keypoints, processed)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--feature", choices=list(DIM), default="pos", help="입력 특징: pos(좌표) / posvel(좌표+속도)")
    ap.add_argument("--tag", default=None, help="결과 폴더 이름")
    args = ap.parse_args()

    global FEATURE
    FEATURE = args.feature
    classes, videos = list_videos(ROOT / "data" / args.data)
    suffix = "" if args.feature == "pos" else f"_{args.feature}"
    tag = args.tag or ("exp0_val" if args.mode == "val" else
                       f"test_{args.model}_{args.data}{suffix}" if args.mode == "test" else
                       f"{args.mode}_{args.model}_{args.data}{suffix}")
    print(f"device={DEVICE}  classes={classes}  videos={len(videos)}")
    {"val": mode_val, "loo": mode_loo, "test": mode_test}[args.mode](classes, videos, args, ROOT / "results" / tag)


if __name__ == "__main__":
    main()
