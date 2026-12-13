"""
레포에 들어 있는 키포인트만으로 보고서의 모든 결과를 다시 만든다 (원본 영상 불필요).
실행 (레포 폴더에서):  python scripts/run_all.py
  1) 품질 점검  2) 방향 정규화  3) stand 분리  4) 제공 베이스라인(p2→p3)
  5) 실험 0~4 평가  6) 데모 예측  7) 실험 5  8) 그림
영상에서 키포인트를 새로 뽑으려면 먼저 p1_1_extract_local.py (--test, --demo) 를 실행한다.
"""
import subprocess
import sys

STEPS = [
    "scripts/p1_3_check_quality.py",
    "scripts/p1_3_check_quality.py --test",
    "scripts/p1_4_normalize_facing.py",
    "scripts/p1_4_normalize_facing.py --src test_keypoints --dst test_facing_norm",
    "scripts/p1_5_relabel_idle.py",
    "scripts/p1_5_relabel_idle.py --src test_facing_norm --dst test_facing_norm_stand",
    "scripts/p2_create_dataset.py",
    "scripts/p3_train_mlp.py",
    "scripts/p3_2_evaluate.py --mode val",
    "scripts/p3_2_evaluate.py --mode loo --data raw_keypoints",
    "scripts/p3_2_evaluate.py --mode loo --data facing_norm",
    "scripts/p3_2_evaluate.py --mode loo --data facing_norm_stand",
    "scripts/p3_2_evaluate.py --mode loo --data facing_norm_stand --feature posvel",
    "scripts/p3_2_evaluate.py --mode test --data raw_keypoints --test-data test_keypoints",
    "scripts/p3_2_evaluate.py --mode test --data facing_norm --test-data test_facing_norm",
    "scripts/p3_2_evaluate.py --mode test --data facing_norm_stand --test-data test_facing_norm_stand",
    "scripts/p3_2_evaluate.py --mode test --data facing_norm_stand --test-data test_facing_norm_stand --feature posvel",
    "scripts/p4_1_demo.py --data facing_norm",
    "scripts/p4_1_demo.py --data facing_norm_stand",
    "scripts/p4_1_demo.py --data facing_norm_stand --feature posvel",
    "scripts/p5_motion_gate.py",
    "scripts/make_figures.py",
]

for s in STEPS:
    print(f"\n===== python {s}", flush=True)
    r = subprocess.run([sys.executable, *s.split()])
    if r.returncode:
        sys.exit(f"실패: {s}")
print("\n모든 단계 완료 → results/")
