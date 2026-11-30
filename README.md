# 3D Motion Data Post-Processing (AI & ML · Assignment 02)

> 코드와 결과는 모두 [`final_project/`](final_project/) 폴더에 있습니다. 아래 경로는 모두 `final_project/` 기준이며, 실행 명령은 `cd final_project` 후에 입력합니다.

MediaPipe BlazePose 로 춤 영상에서 3D 모션을 추출하고, 문제를 분석한 뒤 후처리해 **Unity 캐릭터에서 자연스럽게 재생되도록** 만든 과제입니다.

- 영상: CORTIS – REDRED 안무 거울모드 (YouTube Shorts `wxtKuyFD09k`), 1080×1920 · 30 fps · 997 frames · BlazePose 33 landmarks
- 보고서: `[보고서 PDF 링크]`
- Unity 데모 영상: `[영상 링크]`


## ✅ 교수님 확인 가이드 (5분)

| # | 확인할 것 | 어디서 |
|---|---|---|
| 1 | **최종 결과를 Unity 에서 재생** | `final_project/data/output/unity_csv/5_Final.csv` 를 교수님 Unity 프로젝트 `BlazePose.unity` 에서 불러와 재생 (비교: `2_Professor_Baseline.csv`) |
| 2 | **세 버전 비교 수치** | `final_project/data/output/final/comparison.csv` · 아래 5장 표 |
| 3 | **전후 비교 그림** | `final_project/data/output/visualization/report_*.png` (그래프), `viser_single_*.png` (같은 프레임 비교) |
| 4 | **교수님 코드와 내가 작성한 코드 구분** | 교수님: `scripts/p1_*.py`, `utils/` (수정 없음) · 직접 작성: `scripts/intermediate/`, `scripts/final/` |
| 5 | (선택) **바로 실행해 보기** | `cd final_project` → `python scripts/final/view.py baseline final` → 브라우저 `http://localhost:8080` |

결과 파일이 모두 포함되어 있어 1–4 는 실행 없이 확인할 수 있습니다.

---

## 1. 실행 없이 결과 바로 보기

| 보고 싶은 것 | 파일 |
|---|---|
| **최종 결과 (Unity 용 CSV)** | `data/output/unity_csv/5_Final.csv` |
| 세 버전 비교 수치표 | `data/output/final/comparison.csv` |
| Raw 문제 분석 그래프 | `data/output/visualization/report_raw_problems.png` |
| 내 수정본의 개선 그래프 | `data/output/visualization/report_my_implementation.png` |
| Unity 캐릭터 발 높이 비교 (Python 시뮬레이션) | `data/output/visualization/report_final_unity_sim.png` |
| 같은 프레임 Viser 캡처 (버전별) | `data/output/visualization/viser_single_f{49,262,470,577}_{raw,professor,my,final}.png` |
| 원본 영상 + Raw / Baseline / Final 나란히 (Python 렌더, Unity 아님) | `data/output/final/comparison_video.mp4` |
| 알고리즘 선택 근거 실험 E1–E5 | `data/output/experiments/E1~E5_*.csv` |

---

## 2. 비교하는 세 가지 버전 (+ Raw)

| 버전 | 무엇인가 | 코드 | 결과 파일 |
|---|---|---|---|
| Raw (기준) | 교수님 p1 으로 추출한 그대로 | `scripts/p1_create_raw_keypoints.py` *(교수님)* | `1_temporal_postprocess/raw.npy`, `unity_csv/1_Raw.csv` |
| **Professor's Baseline** | 교수님 제공 후처리: 매 프레임 가장 낮은 발끝을 y = 0 | `scripts/p1_2_post_processing.py` *(교수님)* | `1_temporal_postprocess/professor_baseline.npy`, `unity_csv/2_Professor_Baseline.csv` |
| **My Implementation** | 내가 추가 구현한 시간축 후처리 + 팔 복원 (개선 1 + 2) | `scripts/intermediate/step1_temporal_fix.py` → `step2_arm_fix.py` *(직접 작성)* | `2_xcross_arm_depth/improve2_xcross_arm_depth.npy`, `unity_csv/4_Improve2_XCross_ArmDepth.csv` |
| **Final Implementation** | Unity 캐릭터(Ch35)에 맞춘 최종 후처리 | `scripts/final/final_unity_fit.py` *(직접 작성)* | `final/final.npy`, `unity_csv/5_Final.csv` |

- Professor's Baseline 은 **독립적인 비교군**입니다. 제 파이프라인은 Baseline 결과가 아니라 Raw 에서 다시 시작합니다.
- 개선 1 만 적용한 결과(`improve1_temporal.npy`, `3_Improve1_Temporal.csv`)는 세부 실험(E1, E2)에 사용합니다.

---

## 3. 교수님 코드와 직접 작성한 코드

| 구분 | 파일 | 비고 |
|---|---|---|
| 교수님 코드 (수정 없음) | `scripts/p1_create_raw_keypoints.py` | `url_list` 만 과제 영상으로 지정 |
| | `scripts/p1_2_post_processing.py`, `utils/viser_test.py`, `environment.yml` | 원본 그대로 |
| | `scripts/p2_create_dataset.py`, `p3_train_mlp.py`, `p4_predict.py` | 템플릿 원본 (이번 과제에서는 사용 안 함) |
| 직접 작성 | `scripts/intermediate/`, `scripts/final/` | 아래 4장 |

---

## 4. 후처리 과정

```
Raw ──► Professor's Baseline (비교군: 높이만 보정)
 │
 └──► [My Implementation]                          [Final Implementation]
      step1_temporal_fix.py                        final_unity_fit.py
       1 좌우 라벨 교정 (Viterbi)                     7 팔 방향을 원본 2D 영상과 정렬
       2 순간 튐 보간 (Hampel + out-and-back)        8 대칭 안무 구간 좌우 팔 대칭 (f18–55, f81–114)
       3 Butterworth 12 Hz zero-phase 필터           9 손이 몸통 뒤로/다리 안으로 가지 않게
       4 접지 프레임 기반 바닥 높이                    10 Ch35 캐릭터 기준 바닥 맞춤 + 2-Bone 발 IK
      step2_arm_fix.py                                 + 몸통 안으로 들어간 팔 최소 회전
       5 X자로 가려진 팔 복원 (수동 2D 키프레임 26개)
       6 팔 앞뒤 깊이 부호 보정 (Viterbi)
```

**왜 Final 단계가 필요했나:** My Implementation 은 데이터상으로는 깨끗하지만, Unity 는 좌표를 그대로 쓰지 않고 *뼈 방향 × Ch35 캐릭터 뼈 길이*로 몸을 다시 만듭니다. 그래서 캐릭터에서는 여전히 발이 바닥 아래로 내려가고(861 / 997 프레임) 팔이 몸통을 뚫었습니다(212 프레임). 교수님 `BlazeDataExtraction.cs` 의 배치 방식과 Ch35 뼈대(`scripts/final/ch35_skeleton.json`)를 Python 으로 재현해 캐릭터 기준으로 검사·보정했습니다. Unity 프로젝트 자체는 수정하지 않았습니다.

---

## 5. 결과 요약 (`data/output/final/comparison.csv`)

| 지표 | Raw (기준) | Professor's Baseline | My Implementation | **Final** |
|---|---|---|---|---|
| 순간 튐 후보 (개) | 547 | 547 | 113 | 117 |
| 떨림 중앙값 (mm) | 29.2 | 29.2 | 22.6 | 23.4 |
| 몸통 60°/frame 이상 뒤집힘 (프레임) | 13 | 13 | 0 | **0** |
| 팔 각도 오차 vs 원본 2D (°) | 8.17 | 8.17 | 7.89 | **4.59** |
| Unity 시뮬레이션: 발이 바닥 아래 (프레임/997) | 997 | 956 | 861 | **0** |
| Unity 시뮬레이션: 팔이 몸통 안 (프레임) | 196 | 196 | 212 | **12** |
| 손동작 최고 속도 유지율 최소 / 평균 (%) | 100 / 100 | 100 / 100 | 69.6 / 95.1 | 70.2 / 97.1 |

- 모든 지표는 같은 997 프레임, 골반 중심 좌표, Raw 로 정한 같은 임계값으로 계산했습니다.
- "Unity 시뮬레이션" 수치는 Python 으로 재현한 값이며, Unity 안에서 측정한 값이 아닙니다.
- Final 은 캐릭터 품질을 얻는 대신 떨림(+0.9 mm), 튐 후보(+4), 뼈 길이 변동(11.67 → 12.19 %)이 조금 나빠졌습니다.

---

## 6. 실행 방법

### 환경
```bash
conda env create -f final_project/environment.yml   # 교수님 환경 (이름: ai_ml_final)
conda activate ai_ml_final
```
검증한 환경: Python 3.9.25, numpy 1.26.4, scipy 1.13.1, pandas 2.3.3, matplotlib 3.9.4, opencv-python 4.11.0.86, mediapipe 0.10.21, viser 1.1.1

### 재생만 하기 (결과가 이미 들어 있어 바로 실행됩니다)
```bash
cd final_project
python scripts/final/view.py raw final          # 왼쪽 Raw, 오른쪽 Final
python scripts/final/view.py baseline final     # 이름: raw, baseline, improve1, improve2, final
```
브라우저에서 터미널의 `→ 실제 주소:` 줄(보통 `http://localhost:8080`)을 엽니다. 교수님 `viser_test.py` 가 출력하는 `4242` 주소는 실제 주소가 아닙니다.

### 처음부터 다시 만들기
```bash
cd final_project
python scripts/intermediate/step1_temporal_fix.py   # Raw, Professor's Baseline, 개선 1 저장
python scripts/intermediate/step2_arm_fix.py        # 개선 2 = My Implementation
python scripts/final/final_unity_fit.py             # Final → unity_csv/5_Final.csv
python scripts/final/evaluate.py                    # comparison.csv, 비교 그림
python scripts/final/experiments.py                 # 실험 E1–E5
python scripts/final/report_figures.py              # 보고서 그래프
```
- 입력은 `data/raw_keypoints/` 의 3D·2D 키포인트(.npz)이므로 원본 영상 없이 실행됩니다. 같은 입력이면 결과 CSV·npy 는 매번 동일합니다.
- 원본 영상은 저작권·용량 때문에 올리지 않았습니다. 필요하면 `python scripts/p1_create_raw_keypoints.py` 로 다시 받고 추출할 수 있습니다. 영상이 없으면 `evaluate.py` 는 비교 영상 생성만 건너뜁니다.

---

## 7. Unity 에서 보기

1. 교수님 Unity 프로젝트에서 `Assets/Scenes/BlazePose.unity` 를 열고 ▶ Play
2. Hierarchy 의 `World` 선택 → Inspector `CSV Loader` 에서 `data/output/unity_csv` 폴더 선택
3. `Selected File` 을 고르고 `reset & play animation`
   - Professor's Baseline: `2_Professor_Baseline.csv`
   - My Implementation: `4_Improve2_XCross_ArmDepth.csv`
   - Final: `5_Final.csv`

특정 프레임(예: 49, 262)에서 멈추려면 Play 중 Inspector 를 Debug 모드로 바꿔 `Start Frame` 을 입력한 뒤 재생하고 Pause / Step 을 사용합니다. CSV 형식은 교수님 `export_unity_csv()` 그대로입니다(`frame,landmark,x,y,z,visibility`, 997 × 33 행).

---

## 8. 알고리즘 선택 근거 실험 (`scripts/final/experiments.py`)

| 실험 | 내용 | 결론 |
|---|---|---|
| E1 | 스무딩 필터 비교: Moving Average, Savitzky–Golay, Butterworth 6–14 Hz | MA·SG 는 실제 손동작 속도를 절반 이상 잃음 → 기준(≥ 85 %)을 통과하는 가장 강한 필터 **BW 12 Hz** 선택 |
| E2 | 개선 1 단계별 제외 및 처리 순서 | 좌우 교정을 빼면 튐은 줄지만 몸통 뒤집힘 2개가 남음 → 모든 단계 필요, 좌우 교정을 스무딩보다 먼저 |
| E3 | 바닥 방식 비교: 교수님 방식 / 접지 기반 / 캐릭터 맞춤 | 데이터상 완벽한 바닥도 캐릭터 발은 뚫음 → 캐릭터 기준 맞춤 필요 |
| E4 | 최종 단계 제약별 제외 | 캐릭터 맞춤(10)이 결정적, 2D 정렬(7)이 팔 오차를 절반으로 줄임 |
| E5 | 뼈 길이 고정 | 뼈 길이 변동은 0 이 되지만 튐 증가·손동작 손실 → 채택 안 함 |

---

## 9. 폴더 구조

```
final_project/
├── README.md · environment.yml · .gitignore
├── utils/viser_test.py                    교수님 Viser 뷰어
├── scripts/
│   ├── p1_create_raw_keypoints.py         교수님: 영상 → 3D 키포인트
│   ├── p1_2_post_processing.py            교수님: 기본 후처리 (Baseline), Unity CSV 내보내기
│   ├── p2~p4_*.py                         교수님 템플릿 (미사용)
│   ├── intermediate/                      My Implementation
│   │   ├── step1_temporal_fix.py          1–4 좌우 라벨 · 튐 · 필터 · 바닥
│   │   ├── step2_arm_fix.py               5–6 가려진 팔 · 깊이 부호
│   │   └── manual_keyframes.csv           X자 구간 손목 위치 (원본 영상에서 직접 표시)
│   └── final/                             Final Implementation + 평가
│       ├── final_unity_fit.py             7–10 Unity 캐릭터 맞춤 → 5_Final.csv
│       ├── ch35_skeleton.json             Unity Ch35 캐릭터 뼈대
│       ├── evaluate.py                    비교 지표 · 그림
│       ├── experiments.py                 실험 E1–E5
│       ├── report_figures.py              보고서용 그래프 · Viser 캡처
│       └── view.py                        Viser 재생
└── data/
    ├── raw_keypoints/                     입력: 3D 키포인트(.npz) · 2D 키포인트(_pose2d.npz)
    └── output/
        ├── 0_problem_analysis/            Raw 문제 그림
        ├── 1_temporal_postprocess/        Raw · Baseline · 개선 1 (.npy), 좌우 교정·튐 보간 기록
        ├── 2_xcross_arm_depth/            개선 2 = My Implementation (.npy), 팔 복원 기록
        ├── final/                         Final (.npy), comparison.csv, 그림, 비교 영상
        ├── unity_csv/                     Unity 용 CSV 5개 (1_Raw ~ 5_Final)
        ├── experiments/                   E1–E5 결과
        └── visualization/                 보고서 그래프, Viser 캡처
```

---

## 10. 한계

- 카메라가 하나라 팔의 앞뒤 깊이는 추정값입니다. 정답 모션 캡처가 없어 모든 지표는 대리 지표입니다.
- 팔을 가로로 겹친 f277–283 은 영상에서도 판단할 수 없어 보정하지 않았습니다.
- f451 의 빠른 손동작은 속도가 70 % 로 줄었습니다(나머지 ≥ 90 %).
- Unity 시뮬레이션 기준 팔이 몸통 안에 들어가는 12 프레임이 남아 있습니다.
- X자 키프레임과 대칭 구간은 이 영상에 맞춘 수동 입력입니다. 다른 영상에는 다시 지정해야 합니다.
- Final 은 Ch35 캐릭터 기준입니다. 다른 캐릭터를 쓰면 그 캐릭터의 뼈대로 `ch35_skeleton.json` 을 다시 만들어야 합니다.
