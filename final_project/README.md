# 3D Motion Data Post-Processing (AI & ML)

영상: CORTIS – REDRED 안무 거울모드 (youtube.com/shorts/wxtKuyFD09k), 997 frames · 30 fps · MediaPipe BlazePose 33 landmarks.
작업 흐름: **교수님 코드(p1)로 영상에서 3D 키포인트 추출 → 중간 단계 수정 → 최종 수정**. 코드는 `scripts/` 안에서 이 세 묶음으로 나뉘고, 결과는 `data/output/` 에 있습니다.

## 구조
```
final_project/
├── data/
│   ├── raw_videos/        원본 영상 (GitHub 제외)
│   ├── raw_keypoints/     3D 키포인트 .npz (교수님 p1) + 2D 키포인트 _pose2d.npz
│   ├── test_keypoints/    (템플릿, 사용 안 함)
│   └── output/
│       ├── 0_problem_analysis/      Raw 문제 분석 그림
│       ├── 1_temporal_postprocess/  Raw·교수님 Baseline·개선 1 모션(.npy), 교정 기록, 그림
│       ├── 2_xcross_arm_depth/      개선 2 모션, X자 보정·깊이 보정 기록, 그림
│       ├── final/                   최종 모션, 단계별 비교표·그림·비교 영상(Python 렌더, Unity 아님)
│       ├── experiments/             비교 실험 결과 E1~E5 (.csv)
│       ├── visualization/           교수님 Viser 전후 비교 캡처 (.png)
│       └── unity_csv/               Unity 용 CSV 5개
├── scripts/
│   ├── p1_create_raw_keypoints.py   ┐
│   ├── p1_2_post_processing.py      │ ① 교수님 코드 (p1 은 url_list 만 과제 영상으로 변경)
│   ├── p2_create_dataset.py, p3_train_mlp.py, p4_predict.py ┘
│   ├── intermediate/                ② 중간 단계 수정 코드
│   │   ├── step1_temporal_fix.py      좌우 뒤집힘 · 순간 튐 · 떨림 · 바닥 높이
│   │   ├── step2_arm_fix.py           X자 가려진 팔 · 팔 앞뒤 깊이
│   │   └── manual_keyframes.csv       X자 구간 수동 키프레임
│   └── final/                       ③ 최종 코드
│       ├── final_unity_fit.py         Unity 캐릭터 기준 최종 보정 → 5_Final.csv
│       ├── evaluate.py, view.py       비교 지표·그림 / 재생
│       ├── experiments.py             비교 실험 E1~E5 (필터·단계 제외·바닥·뼈 길이)
│       ├── report_figures.py          보고서용 영문 그래프·Viser 동일 프레임 캡처 (결과 값 변경 없음)
│       └── ch35_skeleton.json         Unity 캐릭터 뼈대
├── utils/viser_test.py    (교수님 원본)
└── environment.yml        (교수님 원본)
```
교수님 P2~P4(데이터셋·MLP 학습·예측)는 이번 과제(모션 후처리) 범위 밖이라 대응 코드·모델이 없습니다.

## 교수님 원본 vs 개선
| | 교수님 Baseline (`p1_2_post_processing.create_height_corrected_target`) | 개선 |
|---|---|---|
| 높이 | 매 프레임 최저 발끝을 y=0 | 접지 프레임 기준 바닥 + Unity 캐릭터 발 기준 맞춤 |
| 떨림·튐·좌우 뒤집힘 | 처리 안 함 | 중간 단계 1 |
| 가려진 팔·깊이 오류 | 처리 안 함 | 중간 단계 2 + 최종 |

## 핵심 개선 과정
**중간 단계 1 — 시간축 후처리** (`scripts/intermediate/step1_temporal_fix.py`)
좌우 라벨 교정(그룹별 2상태 Viterbi) → 순간 튐 보간(Hampel + 몸통 방향 out-and-back 전신 보간) → Butterworth 12 Hz zero-phase 스무딩 → 접지 기반 높이 보정.

**중간 단계 2 — 2D 근거 팔 복원** (`scripts/intermediate/step2_arm_fix.py`)
X자로 팔을 교차하면 MediaPipe 가 가려진 왼손목을 짧게 잡음 → 원본 영상 수동 키프레임(`manual_keyframes.csv`, 26프레임)으로 2D 손목을 바로잡고 아래팔 길이를 유지해 3D 복원. 팔이 몸 앞↔뒤로 튀는 깊이 부호를 2D 원근 + Viterbi 로 보정.

**최종 — Unity 캐릭터 맞춤** (`scripts/final/final_unity_fit.py`)
팔 뼈의 정면 방향을 원본 2D 와 일치, 대칭 안무 구간 왼팔 = 오른팔 좌우 반전, 어깨보다 낮은 손이 허리 뒤로 넘어가면 몸통 기준면 바로 앞까지만 옮김(앞으로 과하게 튀지 않게), 손-다리 관통 방지.
교수님 Unity 배치 방식(`BlazeDataExtraction.cs`)과 Ch35 캐릭터 뼈대(`ch35_skeleton.json`)를 Python 으로 재현해
캐릭터 발이 바닥을 뚫지 않도록 높이를 맞추고, 두 발 접지 시 뜬 발은 2관절 IK, 캐릭터 몸통 안으로 들어가거나 허리 뒤로 간 손·뒤로 꺾인 팔꿈치는 필요한 최소 각도만 앞으로 회전.

## 결과 (`data/output/final/comparison.csv`)
| | Raw | 교수님 Baseline | 중간 1 | 중간 2 | **최종** |
|---|---|---|---|---|---|
| 순간 튐 후보 | 547 | 547 | 115 | 113 | **117** |
| 떨림 중앙값 [mm] | 29.2 | 29.2 | 22.6 | 22.6 | 23.4 |
| 몸통 60° 이상 회전 프레임 | 13 | 13 | 0 | 0 | **0** |
| Unity 발 바닥 관통 프레임 | 997 | 956 | 861 | 861 | **0** |
| Unity 팔 몸통 관통 프레임 | 196 | 196 | 191 | 212 | **12** |
| Unity 팔 각도 오차 vs 원본 2D [°] | 8.2 | 8.2 | 8.2 | 7.9 | **4.6** |

Unity 항목은 Ch35 캐릭터(장면 4배, human_size_scale 5) 배치를 Python 으로 재현해 계산한 값입니다.

## 실행 (final_project 폴더, conda 환경)
```bash
python scripts/p1_create_raw_keypoints.py           # ① 교수님 코드: 영상 다운로드 + 3D 키포인트 (처음 한 번)
python scripts/intermediate/step1_temporal_fix.py   # ② 중간 단계 1 (교수님 Baseline 도 함께 저장)
python scripts/intermediate/step2_arm_fix.py        # ② 중간 단계 2 (2D 키포인트가 없으면 자동 추출)
python scripts/final/final_unity_fit.py             # ③ 최종 → unity_csv/5_Final.csv
python scripts/final/evaluate.py                    # 비교표·그림·비교 영상
python scripts/final/experiments.py                 # 비교 실험 E1~E5 → data/output/experiments/
python scripts/final/report_figures.py              # 보고서 그래프 → data/output/visualization/report_*.png
python scripts/final/view.py baseline final         # 나란히 재생 (http://localhost:8080)
```
`view.py` 실행 시 교수님 `utils/viser_test.py` 가 `http://localhost:4242` 를 출력하지만 실제 주소는 그 아래 `→ 실제 주소:` 줄(기본 8080, 사용 중이면 8081…)입니다.
검증 환경: Python 3.9.25, numpy 1.26.4, scipy 1.13.1, pandas 2.3.3, matplotlib 3.9.4, opencv-python 4.11.0.86,
mediapipe 0.10.21, viser 1.1.1. 사용 패키지는 모두 `environment.yml` 에 포함되어 있습니다.

## Unity 연동
1. `AI_ML_Unity_Final/UnityProject` 에서 `Assets/Scenes/BlazePose.unity` 를 열고 ▶ Play
2. Hierarchy 의 `World` 선택 → Inspector `CSV Loader: Load CSV File Directory` → `data/output/unity_csv` 선택
3. 번호 칸에서 `Selected File` 이 `5_Final.csv` 인지 확인 → `reset & play animation`

CSV 형식은 교수님 `export_unity_csv()` 그대로(`frame,landmark,x,y,z,visibility`, 997×33 행)입니다.
최종 보정은 Ch35 캐릭터 기준이므로 캐릭터를 바꾸면 해당 `.fbx.meta` 의 skeleton 으로 `ch35_skeleton.json` 을 다시 만들어야 합니다.

## 비교 실험 (`scripts/final/experiments.py`)
E1 스무딩 필터(MA/SG/BW, BW 6–14 Hz) · E2 중간 단계 1 단계별 제외·처리 순서 · E3 바닥 방식 · E4 최종 단계 제약별 제외 · E5 뼈 길이 정규화(채택 안 함).
입력·평가 기준은 모두 동일(Raw 기준 임계값, 골반 중심 좌표).

## 한계
단일 카메라라 팔·발의 앞뒤 깊이는 2D 원근으로만 추정, X자 키프레임은 수동 표시(±10 px), 팔을 가로로 겹친 f277–283 은 판단 불가로 보정하지 않음.
Unity 코드가 손목 회전·팔 비틀림·척추 굽힘을 반영하지 않아 손 방향·숙이는 모양은 영상과 다를 수 있습니다.
수동 입력(X자 키프레임, `SYM_RANGES`)은 이 영상 전용이며, 두 번째 영상 일반화 실험은 아직 하지 않았습니다.
