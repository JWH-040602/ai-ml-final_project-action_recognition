"""
로컬 mp4 영상에서 MediaPipe 3D 키포인트를 한 번에 추출한다.

제공 코드 p1_create_raw_keypoints.py 와 같은 설정·같은 저장 형식을 쓰되,
  - 유튜브 다운로드 대신 data/raw_videos/<클래스>/*.mp4 를 읽고
  - 영상마다 새 Pose 모델을 만들어 앞 영상의 추적 상태가 넘어오지 않게 하고
  - 영상 fps·전체 프레임 수를 함께 저장한다 (품질 점검용).

실행 (final_project_har 폴더에서):
  python scripts/p1_1_extract_local.py            # 학습 영상 → data/raw_keypoints/<클래스>/
  python scripts/p1_1_extract_local.py --test     # 테스트 영상 → data/test_keypoints/<클래스>/
  python scripts/p1_1_extract_local.py --demo     # 데모 영상 → data/demo_keypoints/
  python scripts/p1_1_extract_local.py --overwrite  # 이미 추출한 파일도 다시 추출
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp

ROOT = Path(__file__).resolve().parent.parent


def make_pose():
    # p1_create_raw_keypoints.py 와 동일한 설정
    return mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def extract(video_path, out_path):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose = make_pose()
    rows, frame_idx, detected = [], 0, 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            detected += 1
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                # 제공 코드와 같은 형식: frame, landmark, x, y(부호 반전), z, visibility
                rows.append([frame_idx, i, lm.x, -lm.y, lm.z, lm.visibility])
        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"    {frame_idx}/{total} frames", flush=True)

    cap.release()
    pose.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # "data" 키는 제공 코드(p2, p4)가 그대로 읽는다. fps·n_frames는 추가 정보.
    np.savez(out_path, data=np.array(rows, dtype=np.float64),
             fps=fps, n_frames=frame_idx)
    return fps, frame_idx, detected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="테스트 영상 추출")
    ap.add_argument("--demo", action="store_true", help="데모 연속 영상 추출 (클래스 폴더 없음)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.demo:
        video_dir, kp_dir, pattern = ROOT / "data" / "demo_videos", ROOT / "data" / "demo_keypoints", "*"
    elif args.test:
        video_dir, kp_dir, pattern = ROOT / "data" / "test_videos", ROOT / "data" / "test_keypoints", "*/*"
    else:
        video_dir, kp_dir, pattern = ROOT / "data" / "raw_videos", ROOT / "data" / "raw_keypoints", "*/*"

    videos = sorted(p for p in video_dir.glob(pattern) if p.suffix.lower() in (".mp4", ".mov"))
    if not videos:
        raise SystemExit(f"영상이 없습니다: {video_dir}/<클래스>/*.mp4")

    log = []
    for v in videos:
        out = (kp_dir / f"{v.stem}.npz") if args.demo else (kp_dir / v.parent.name / f"{v.stem}.npz")
        if out.exists() and not args.overwrite:
            print(f"[skip] {out.relative_to(ROOT)} (이미 있음)")
            continue
        print(f"[run ] {v.relative_to(ROOT)}")
        fps, n, det = extract(v, out)
        print(f"       → {out.relative_to(ROOT)}  fps={fps:.1f}  frames={n}  detected={det} ({det / max(n, 1):.1%})")
        log.append([v.parent.name, v.name, round(fps, 2), n, det, round(det / max(n, 1), 4)])

    if log:
        (ROOT / "results").mkdir(exist_ok=True)
        name = "extraction_log_demo.csv" if args.demo else ("extraction_log_test.csv" if args.test else "extraction_log.csv")
        with open(ROOT / "results" / name, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["class", "video", "fps", "frames", "detected", "detected_ratio"])
            w.writerows(log)
        print(f"\n로그 저장: results/{name}")


if __name__ == "__main__":
    main()
