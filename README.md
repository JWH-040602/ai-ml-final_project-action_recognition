# 홈트레이닝 동작 인식 (Video-based Human Action Recognition)

'인공지능과 머신러닝' 기말 프로젝트. 스마트폰 영상에서 MediaPipe 3D 키포인트를 뽑아
**스쿼트(squat) · 오버헤드 익스텐션(overheadextensions) · 점핑잭(jumpingjacks)** 을 분류한다.
세 동작은 각각 하체만 / 팔만 / 전신을 써서, 모델이 맞는 신체 부위의 움직임을 보는지 확인할 수 있다.

- 원본 영상(직접 촬영·YouTube)은 올리지 않고 **키포인트 파일만** 업로드. 영상 출처·촬영 조건은 `data/video_log.csv`
- 최종 모델: **실험 2 – 몸 방향 정규화 + 제공 베이스라인 MLP** (`checkpoints/final_mlp_facing_norm.pth`)

## 환경
- Python 3.9.25 (conda), CPU로 실행 확인 (torch 2.8.0+cpu)
```bash
conda create -n ai_ml_final python=3.9
conda activate ai_ml_final
pip install -r requirements.txt
```
- Windows에서는 **Anaconda Prompt**처럼 conda 환경이 켜진 터미널에서 실행한다. conda가 켜지지 않은 터미널에서 `python`을 입력하면 Microsoft Store 바로가기가 실행되어 스크립트가 돌지 않는다. (`python --version`이 3.9.x로 나오면 정상)

## 결과 재현 (README만 보고 실행)
레포 폴더에서 한 줄로 전체 재현 (키포인트 → 정규화 → 학습 → 평가 → 데모 → 그림):
```bash
python scripts/run_all.py
```
CPU로 약 10~20분. 단계별로 실행하려면 아래 순서를 따른다.

| 단계 | 명령 | 결과 |
|---|---|---|
| 0. (영상이 있을 때만) 키포인트 추출 | `python scripts/p1_1_extract_local.py` / `--test` / `--demo` | `data/raw_keypoints`, `test_keypoints`, `demo_keypoints` |
| 1. 데이터 품질 점검 | `python scripts/p1_3_check_quality.py` (`--test`) | `results/data_quality*.csv` |
| 2. 몸 방향 정규화 | `python scripts/p1_4_normalize_facing.py` / `--src test_keypoints --dst test_facing_norm` | `data/facing_norm`, `data/test_facing_norm` |
| 3. 앞·뒤 정지 구간 → stand (실험 3·4용) | `python scripts/p1_5_relabel_idle.py` / `--src test_facing_norm --dst test_facing_norm_stand` | `data/facing_norm_stand`, `data/test_facing_norm_stand` |
| 4. 제공 베이스라인 학습·예측 | `python scripts/p2_create_dataset.py` → `python scripts/p3_train_mlp.py` → `python scripts/p4_predict.py` | `data/dataset`, `checkpoints/best_mlp.pth`, 테스트 영상 1개 예측(브라우저 viser 재생, Ctrl+C로 종료) |
| 5. 평가 (실험 0~4) | `python scripts/p3_2_evaluate.py --mode val / loo / test --data <폴더> [--feature posvel]` | `results/exp0_val`, `loo_*`, `test_*` |
| 6. 최종 모델 학습·테스트 | `python scripts/p3_2_evaluate.py --mode test --data facing_norm --test-data test_facing_norm` | `checkpoints/final_mlp_facing_norm.pth`, `results/test_mlp_facing_norm` |
| 7. 데모 (연속 영상) | `python scripts/p4_1_demo.py --data facing_norm` | `results/demo/*_timeline.png, *_summary.txt` |
| 8. 실험 5 (정지 게이트) | `python scripts/p5_motion_gate.py` | `results/exp5_gate` |
| 9. 보고서 그림 | `python scripts/make_figures.py` | `results/figures/` |

데모 라벨 영상 만들기 (원본 영상이 있는 노트북에서만, 3분 이내로 자름):
```bash
python scripts/p4_1_demo.py --data facing_norm --video --start 21.6 --end 201.6
```

## 데이터
| 구분 | 구성 |
|---|---|
| 학습 15개 | 클래스당 5개 = 본인 촬영 정면·45°·측면(체력단련실, 반팔, 모자) + YouTube 2개(출처: `video_log.csv`) |
| 테스트 9개 | 클래스당 정면·측면·**후면(학습에 없는 각도)**. 친구 자취방, 긴팔·다른 색, 모자 없음, 다른 날짜 (같은 사람) |
| 데모 1개 | 3분 21초 연속 영상: 세 동작 + 서 있기 + 바로 전환 + 몸 회전 + 팔을 앞으로 뻗은 스쿼트. 정답 구간 `data/demo_labels.csv` |

- 입력: MediaPipe `pose_world_landmarks` 33관절 × (x, y, z), 30프레임 창(stride 15) → `(N, 30, 99)`
- 학습·검증은 **영상 단위**로 분할. 테스트 영상은 학습·검증 어디에도 쓰지 않음

## 실험 요약
| # | 진단 | 바꾼 것 | 결과 |
|---|---|---|---|
| 0 | – | 제공 베이스라인 MLP, 공식 분할 | val 99.1% (검증 3개가 모두 본인·같은 장소) |
| 1 | 검증이 같은 사람·장소라 낙관적 | 평가를 Leave-One-Video-Out(시드 3개)로 | 78.5%, 영상 12/15 – 카메라 방향이 같은 영상끼리 헷갈림 |
| 2 | 모델이 동작이 아닌 카메라 방향을 학습 | 엉덩이 벡터 기준 몸 방향 정규화 | LOO 100%, **테스트 97.7% (9/9)**, 데모 동작 구간 93.7% |
| 3 | 데모에서 서 있기가 점핑잭(확신도 0.9↑) – 영상 앞뒤 정지 프레임이 동작 라벨 | 앞뒤 정지 구간을 stand 클래스로 | 데모 stand 0→83%, 대신 테스트 65.8% (동작을 stand로) |
| 4 | 모델이 자세만 보고 움직임을 못 봄 | 입력에 관절 속도 추가 (30×198) | 테스트 58.0% – 개선 없음 |
| 5 | 정지를 학습 대신 규칙으로 가르면? | 실험 2 + 움직임 크기 게이트 | 데모 동작 64.5% – 운동 중 멈춤도 정지로 판정 |

→ 동작 분류는 실험 2가 가장 좋아 최종 모델로 선택. '서 있기'는 1초 창으로는 운동 중 잠깐 멈춤과 구분되지 않는 한계로 남김.
그림: `results/figures/`, 수치: `results/figures/experiment_summary.csv`

## 폴더 구조
```
scripts/   p1_1 추출 · p1_3 품질 · p1_4 방향 정규화 · p1_5 stand 분리 · p2/p3 제공 베이스라인
           p3_2 평가(val/loo/test) · p4_1 데모 · p5 게이트 · make_figures · run_all
           motion_utils(지표·후처리) · features(입력 특징)
utils/     viser 시각화 (제공)
data/      raw_keypoints · test_keypoints · demo_keypoints (키포인트만), video_log.csv, demo_labels.csv
checkpoints/  best_mlp.pth(실험 0) · final_mlp_*.pth
results/   실험별 혼동 행렬·영상별 정확도·요약, demo, figures
```
