# 어깨 외전 3가지 수행 방식 분류 (MediaPipe 3D 키포인트 + MLP)

재활 동작인 어깨 외전(팔을 옆으로 들어 올리기)을 세 가지 수행 방식으로 나누어 분류한다.
- class00: 팔꿈치를 편 정자세 / class01: 팔꿈치를 굽힌 동작 / class02: 몸통을 기울인 동작
- 영상에서 MediaPipe Pose로 3D 관절 좌표를 뽑고, 1초 구간(30프레임)을 MLP로 분류한다.
- 원본·데모 영상은 저장소에 올리지 않고, 키포인트(npz)와 라벨, 학습된 모델, 결과만 올린다.

## 환경
- Python 3.12.10 (Windows, `py` 런처 기준)
- `py -m pip install -r requirements.txt`
- Mac/Linux: `py`를 `python3`로, 경로의 `\`를 `/`로 바꿔 실행한다.
- 모든 경로는 저장소 폴더 기준 상대 경로이며, 저장소를 어디에 풀어도 같은 위치에서 실행하면 된다(`cd 저장소폴더`).

## 폴더 구조 (원본 영상은 저장소에 포함하지 않음)
```
scripts/   p1_create_raw_keypoints.py, build_dataset.py, train_baseline.py,
           train_provided_mlp.py, analyze_motion.py, compare_runs.py,
           demo_predict.py, evaluate_model.py, prepare_repo.py
data/      raw_keypoints*/ (키포인트 npz), dataset*/ (윈도우, splits.json)
results/   baseline/, exp2_s42/ ..., comparison/, motion_analysis/
videos/ subtle/ demo/   (로컬 전용: 클래스별 class00_v01.mp4 형식)
```

## 재실행 순서
**영상 없이 재현 (권장 확인 순서)** — 저장소에 키포인트와 분할 정보가 들어 있으므로 영상 없이 아래가 실행된다.
```
py scripts\build_dataset.py
py scripts\train_baseline.py
py scripts\build_dataset.py --extra-dir data\raw_keypoints_subtle
py scripts\train_baseline.py --dataset data\dataset_subtle\windows.npz --train-splits train extra_train --name exp2_s42 --seed 42
```

**영상부터 다시 하려면 (영상은 저장소에 없음)** 학습 영상은 `videos\`, 덜 정확한 동작 영상은 `subtle\`에 `class00_v01.mp4` 형식으로 둔다.
```
py scripts\p1_create_raw_keypoints.py
py scripts\build_dataset.py
py scripts\train_baseline.py                      # 실험 1 (베이스라인)

py scripts\p1_create_raw_keypoints.py --input-dir subtle --out-dir data\raw_keypoints_subtle --preview-dir data\previews_subtle
py scripts\analyze_motion.py --set original=data\raw_keypoints --set subtle=data\raw_keypoints_subtle
py scripts\build_dataset.py --extra-dir data\raw_keypoints_subtle
py scripts\train_baseline.py --dataset data\dataset_subtle\windows.npz --train-splits train --name baseline_s42 --seed 42
py scripts\train_baseline.py --dataset data\dataset_subtle\windows.npz --train-splits train extra_train --name exp2_s42 --seed 42
py scripts\compare_runs.py --group baseline=baseline_s42,baseline_s43,baseline_s44 --group exp2=exp2_s42,exp2_s43,exp2_s44
```
(시드 43, 44도 같은 방식으로 실행)

**실험 3: 팔꿈치 각도를 입력에 추가** — 입력 한 가지만 바꾼다(좌표 720개 + 좌·우 팔꿈치 각도 60개 = 780개). 영상 분할, 모델 구조, 학습 설정, 학습 영상(`train` + `extra_train`)은 실험 2와 같다.
```
py scripts\train_baseline.py --dataset data\dataset_subtle\windows.npz --train-splits train extra_train --add-elbow-angle --name exp3_angle_s42 --seed 42
py scripts\compare_runs.py --group exp2=exp2_s42,exp2_s43,exp2_s44 --group exp3_angle=exp3_angle_s42,exp3_angle_s43,exp3_angle_s44 --out-name comparison_exp3
```
(시드 43, 44도 같은 방식으로 실행)

**수업 제공 베이스라인 MLP(`p3_train_mlp.py`)와의 비교** — 제공 모델은 33개 랜드마크 전체(30×99=2,970)를 입력으로 받으므로 같은 분할로 33개 랜드마크 데이터셋을 따로 만든다. 입력 관절 수만 다르고 영상 분할은 `splits.json`을 그대로 쓴다.
```
py scripts\build_dataset.py --extra-dir data\raw_keypoints_subtle --all-joints --out-dir data\dataset_subtle_all33 --base-dataset-dir data\dataset
py scripts\train_provided_mlp.py --dataset data\dataset_subtle_all33\windows.npz --train-splits train --name provided_s42 --seed 42
py scripts\train_provided_mlp.py --dataset data\dataset_subtle_all33\windows.npz --train-splits train extra_train --name provided_plus_s42 --seed 42
```
(시드 43, 44도 같은 방식으로 실행. 학습 설정은 제공 코드 그대로: batch 16, 30회, lr 0.001, Dropout·정규화 없음, 검증 정확도가 가장 높은 회차 선택)

## 데모 실행
데모 영상(MP4)은 저장소에 올리지 않고 E-class에 제출한다. 데모 키포인트(`data\raw_keypoints_demo`)와 정답표는 저장소에 있다. 다른 영상으로 시험하려면 아래 두 명령의 `demo\demo_full.mp4` 자리에 본인 영상을 넣고, 정답표 없이 실행하려면 `--labels ...` 부분을 뺀다.
데모 영상은 학습·검증에 쓰지 않은 별도 영상이며, 키포인트를 학습 데이터와 섞이지 않게 따로 뽑는다.
```
py scripts\p1_create_raw_keypoints.py --input-dir demo --out-dir data\raw_keypoints_demo --preview-dir data\previews_demo
py scripts\demo_predict.py --model results\exp2_s42\model.pt --video demo\demo_full.mp4 --labels demo\demo_labels.csv
```
- 정답표(`demo\demo_labels.csv`)는 `start_sec,end_sec,class` 형식이며 `--labels`는 생략 가능(예측 영상만 생성).
- 결과는 `results\demo\`에 저장: `demo_pred.mp4`(예측 라벨·확신도 표시), `demo_timeline.png`, `demo_segments.csv`, `demo_confusion.png`, `demo_metrics.json`.
- 손목 움직임이 12cm 미만인 구간은 "still"로 표시하고 정확도에서 제외한다(표시용 규칙, `--rest-range`로 조정, `--no-rest`로 끔).
- 데모 결과: 동작 중인 프레임 정확도 0.602 (988프레임). class01을 한 번도 예측하지 못함.

## 결과 요약
3번 학습(시드 42·43·44) 평균 ± 편차.

| 평가 세트 | 제공 베이스라인 (학습 영상 9개) | 우리 베이스라인 (학습 영상 9개) | 제공 모델 + 새 영상 (18개) | 우리 최종 모델 = 실험 2 (18개) |
|---|---|---|---|---|
| val 윈도우 정확도 | 1.000 ± 0.000 | 0.990 ± 0.003 | 0.998 ± 0.003 | 1.000 ± 0.000 |
| extra_val 윈도우 정확도 | 0.714 ± 0.039 | 0.634 ± 0.015 | 0.801 ± 0.046 | 0.839 ± 0.011 |
| extra_val macro F1 | 0.641 ± 0.082 | 0.510 ± 0.029 | 0.785 ± 0.046 | 0.825 ± 0.018 |
| extra_val class01 recall | 0.22 | 0.03 | 0.55 | 0.64 |

모델:
- 제공 베이스라인: 수업 제공 `p3_train_mlp.py`의 MLP (입력 30프레임×33랜드마크×xyz = 2,970 → 128 → 64 → 3, Dropout 없음, 정규화 없음).
- 우리 모델: MLP 720→128→64→3 (Dropout 0.2, 입력 30프레임×8관절×xyz, 학습 데이터 기준 z-score), 영상 단위 분할.

실험 3 (새 영상 `extra_val`, 3번 학습 평균): 윈도우 정확도 0.839 ± 0.011 → **0.962 ± 0.004**, class01 recall 0.64 → 0.87, `val` 1.000 유지. 팔꿈치 각도는 좌표에서 계산되는 값이라 새 정보가 아니라 구분하기 쉬운 표현을 준 효과로 해석한다. 평가 영상이 6개뿐이고 가설을 실험 2의 새 영상 오류를 본 뒤에 세웠으므로 데모 등 독립 영상으로 추가 확인이 필요하다. 이 모델은 입력이 780개라 `demo_predict.py`(720개 입력 모델용)에는 아직 연결하지 않았다.

### 읽는 법
- `val` = 원래 검증 영상(정확한 동작 6개), `extra_val` = 덜 정확하게 수행한 새 검증 영상 6개. 둘 다 학습에 쓰지 않았다.
- 정확한 동작만 학습한 베이스라인은 `val` 0.990에서 `extra_val` 0.634로 떨어졌고, 덜 정확한 동작 9개를 학습에 추가한 실험 2는 0.839로 회복했다.
- 수업 제공 베이스라인도 같은 방향으로 떨어졌다(`val` 1.000 → `extra_val` 0.714, class01 맞힌 비율 0.22). 우리 최종 모델은 제공 베이스라인보다 `extra_val`에서 +0.125 높다(편차 0.039보다 큼). 같은 새 영상을 학습시킨 제공 모델(0.801)과의 차이(0.038)는 편차(0.046) 안이라 우열을 단정하지 않는다. 두 모델은 관절 수(33 대 8), 정규화, Dropout, 학습 설정이 모두 달라 어느 요소가 차이를 냈는지는 구분하지 못했다.
- 데모(1분 영상, 학습에 쓰지 않음)에서는 0.602였고 class01을 한 번도 예측하지 못했다.
- 한계: 같은 사람·장소·날짜에 촬영했고 평가 영상이 6개뿐이다. 학습 영상 수가 9→18개로 늘어난 효과와 동작 다양성의 효과를 구분하지 못했다.

## 저장소에 포함된 것 / 제외된 것
- 포함: 코드(`scripts\`), 키포인트(`data\raw_keypoints*`), 영상 분할 정보(`data\dataset\splits.json`), 데모 정답표(`demo\demo_labels.csv`), 학습된 모델(`results\*\model.pt`), 그래프·지표
- 제외: 원본·데모 영상, 미리보기 영상(`*.mp4`), 큰 중간 파일(`windows.npz`는 `build_dataset.py`가 다시 만듦)
