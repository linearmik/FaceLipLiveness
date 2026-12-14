**얼굴 인식 + 랜덤 단어 립리딩 챌린지 + 목소리로 본인 확인과 위조 공격을 함께 막는 인증 시스템**

Face recognition with a random lip-reading challenge and voice verification for liveness & anti-spoofing.

얼굴만 보는 인증은 사진이나 미리 녹화한 영상으로 뚫릴 수 있습니다. 이 프로젝트는 화면에 **매번 다르게 뽑은 단어**를 하나씩 띄우고, 사용자가 그 단어를 말하는 입 모양과 목소리를 함께 확인합니다.

| 막으려는 공격 | 막는 방법 |
|---|---|
| 다른 사람 얼굴 | ② 얼굴 인식 (ArcFace 임베딩 유사도) |
| 사진, 정지 영상 | ④ 립리딩: 입이 움직이지 않으면 탈락 |
| 미리 녹화한 영상 재생 | ③ 챌린지: 단어 순서가 매번 바뀌고 한 번만 쓸 수 있음 |
| 다른 말을 하며 입만 맞춤 | ④ 립리딩: 챌린지 단어가 아니면 "그 외"로 분류되어 탈락 |
| 발화 도중 다른 사람으로 바뀜 | ② 발화 구간의 프레임별 얼굴 유사도 최솟값 확인 |
| 다른 사람이 입 모양 흉내 | ⑤ 목소리 개인화: 등록한 사람 목소리인지 확인 |
| 진짜 얼굴 영상에 다른 목소리를 입힘 (더빙) | ⑤ 입-소리 동기: 입과 소리가 같은 순간에 움직이는지 SyncNet으로 확인 |

---

## 인증 흐름

```mermaid
flowchart LR
    A[웹캠 영상] --> B[① 전처리<br/>얼굴 정렬, 입술 ROI, 입술 좌표]
    C[③ 챌린지<br/>랜덤 단어 생성] -->|단어를 1.5초 간격으로 하나씩 표시| A
    B --> D[② 얼굴 인식<br/>FaceScore]
    B --> E[④ 립리딩<br/>LipReadResult]
    B --> F[⑤ 목소리 개인화 + 입-소리 동기<br/>PersonalScore, 동기 점수]
    M[마이크 음성] --> F
    M -.->|선택| E
    C --> E
    D --> G[⑥ 점수 융합<br/>Decision + 감사로그]
    E --> G
    F --> G
```

1. **얼굴 확인:** 카메라를 보는 동안 품질 좋은 프레임을 골라 등록된 얼굴과 비교합니다.
2. **챌린지 발화:** 화면에 단어 3개가 1.5초 간격으로 하나씩 뜨고, 사용자는 뜨는 대로 따라 말합니다. 영상과 함께 마이크로 목소리를 녹음합니다.
3. **판정:** 얼굴 점수, 챌린지 단어를 말했을 확률, 목소리 개인화 점수, 입-소리 동기 점수를 합쳐 통과 여부와 거부 사유를 냅니다.

---

## 모듈 구성

| 모듈 | 폴더 | 담당 | 상태 | 내용 |
|---|---|---|---|---|
| ① 전처리 | `src/preprocess/` | 김선형 | ✅ 완료 | MediaPipe 478점 → 얼굴 112×112 정렬, 입술 ROI 96×96 흑백, 입술 좌표 40점 정규화, 25fps 리샘플, 품질 프레임 선택 |
| ② 얼굴 인식 | `src/face/` | 황유림 | ✅ 구현 | InsightFace buffalo_l(ResNet-50) 512차원 임베딩, 등록 / 1:1 검증 / 1:N 식별. 원본 이미지 없이 임베딩만 저장 |
| ③ 챌린지 | `src/challenge/` | 이현진 | ✅ 완료 | 단어 8개 중 랜덤 3개, 1회용 uuid, 15초 만료, 같은 단어 연속 금지, 혼동 쌍 분리. 단어는 입 모양(비즘) 거리로 선정 |
| ④ 립리딩 | `src/lipreading/` | 이현진 |  ✅ 완료 | OLKAVS 시각(3D-CNN + ResNet-18) + 음성 프런트엔드 + BiGRU, 단어 8개 + "그 외" 분류기. 학습 모델이 없으면 입 벌림(MAR) 규칙으로 대신 판정 |
| ⑤ 목소리 개인화 + 입-소리 동기 | `src/voice/`<br/>`src/personalization/` | 김선형 | ✅ 완료 | 목소리: ECAPA-TDNN(VoxCeleb) 화자 임베딩 코사인 유사도, 말한 내용과 무관. 팀 3명 같은 날 EER 0%, 처음 보는 날(다른 방) 0.2%<br/>입-소리 동기: SyncNet으로 보이는 입과 들리는 소리가 맞는지 확인 (더빙 공격 대응). 챌린지 영상 구별률 97%, 임계값 1.9<br/>입술 개인화(1차 시도): DTW, 샴 네트워크. 같은 날 EER 3.9%, 다른 날 약 20%로 떨어져 목소리로 교체 (설정으로 다시 켤 수 있음) |
| ⑥ 점수 융합 | `src/fusion/` | 황유림 | ✅ 구현 | 모든 항목이 게이트(하나라도 기준 미달이면 거부), 거부 사유 코드와 화면 문구, 가중 결합 점수(참고값), SQLite 감사로그. 실시간 OpenCV 데모(`scripts/realtime_auth.py`)로 전체 모델 통합 |

공통 자료형(`FrameResult`, `Utterance`, `FaceScore`, `Challenge`, `LipReadResult`, `PersonalScore`, `Decision`)은 `src/common/types.py` 한 파일에 정의되어 있고, 모든 모듈이 이 파일만 import 합니다. 모듈별 입력, 출력 규격은 **[docs/interface.md](docs/interface.md)** 에 있습니다.

---

## 폴더 구조

```
configs/                 설정과 임계값 (코드에 숫자를 직접 쓰지 않고 여기서 읽음)
├── thresholds.yaml      판정 임계값 (얼굴, 챌린지, 목소리, 입-소리 동기), 융합 가중치
├── face.yaml            얼굴 모델, 품질 프레임 기준, 경로
├── lipreading.yaml      립리딩 모델, 학습, 반응 지연, MAR 폴백
├── personalization.yaml 개인화 방법(목소리 / 입술), 입-소리 동기(SyncNet), 템플릿 갱신
└── challenge_vocab.yaml 챌린지 단어 8개, 혼동 쌍, "그 외" 녹화 단어
docs/interface.md        모듈 인터페이스 규격
src/
├── common/              공용 자료형(types), 지표(metrics: EER, FAR/FRR), 설정 로더(config)
├── preprocess/          영상 → 모델 입력 (학습과 실시간 인증이 같은 코드 사용)
├── data/                processed 발화 목록, 화자 단위 split
├── datasets/            GRID 코퍼스 정렬 파일 파싱, 숫자 구간 자르기
├── challenge/           ③ 챌린지 생성 / 1회 소비, 단어 입 모양 거리(viseme)
├── face/                ② 얼굴 인식  model / store / matcher / predict / evaluate
├── lipreading/          ④ 립리딩     model / frontend / audio / dataset / train / predict / mar / evaluate
├── voice/               ⑤ 목소리 개인화 + 입-소리 동기  audio / embed / personalizer / sync / syncnet
├── personalization/     ⑤ 입술 개인화(1차 시도)  dtw / siamese / ensemble / train / evaluate_digits
├── fusion/              ⑥ 점수 융합  decide(판정 순서, 거부 사유) / audit(감사로그)
└── auth/                통합 인증 흐름  pipeline / segment
scripts/                 실행 진입점 (로직 없이 src 함수 호출)
notebooks/               Colab GPU 립리딩 학습 노트북
tests/                   pytest 단위 테스트
data/ models/ results/   (git 제외) 데이터, 모델 가중치(ECAPA, SyncNet 포함), 실험 결과
```

**의존 방향:** `scripts → 모델 패키지 → data, preprocess → common` (역방향 import 금지)

### 챌린지: 숫자 → 단어 (인터페이스 v0.9)

한국어 숫자는 거의 1음절이라 입 모양이 비슷한 쌍(일/이/칠 등)이 많아, 챌린지를 **2~3음절 단어 8개**로 바꿨습니다.

| 번호 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| 단어 | 자동차 | 무지개 | 도서관 | 지하철 | 두부 | 연필 | 눈사람 | 피아노 |

- 립리딩은 단어 8개 + **"그 외"**(챌린지에 없는 말) 9개 클래스로 분류합니다. 다른 말을 하면 "그 외" 확률이 올라가 탈락합니다.
- 공통 자료형 이름이 바뀌었습니다: `Challenge.digits` → `words`, `LipReadResult.pred_digits` / `per_digit_match` → `pred_words` / `per_word_match`, `generate(n_digits=)` → `generate(n_words=)`.
- 녹화 파일은 `word_<번호>_r<회차>.mp4`, "그 외"는 `word_other_r<회차>.mp4`. 예전 `digit_*` 녹화는 "그 외" 학습 데이터로 계속 씁니다.
- `pick_digits`(숫자 규칙)는 GRID 숫자 개인화 평가용으로 그대로 남아 있습니다.
- 자세한 규격은 [docs/interface.md](docs/interface.md) 2, 5, 6장.

---

## 시작하기

### 1. 설치

```bash
pip install -r requirements.txt
```

### 2. 모델 받기

```bash
python scripts/download_models.py
```

- `models/face_landmarker.task`: MediaPipe 얼굴 랜드마크
- `models/buffalo_l/`: InsightFace 얼굴 인식 (`w600k_r50.onnx`)
- `models/ecapa/`: 목소리 화자 인식 ECAPA-TDNN (처음 쓸 때 Hugging Face에서 자동으로 받음)
- `models/syncnet_v2.model`: 입-소리 동기 SyncNet (처음 쓸 때 VGG 사이트에서 자동으로 받음, 연구용 CC BY)

립리딩 사전학습 가중치(`models/olkavs/multiview_lip.pt`, 음성 사용 시 `models/olkavs/audio_visual.pt`)는 라이선스가 명시되어 있지 않아 저장소에 올리지 않습니다. 따로 받아 같은 위치에 두세요.

### 3. 테스트

```bash
pytest
```

모델 파일이나 테스트 사진이 필요한 테스트는 파일이 없으면 자동으로 건너뜁니다.

---

## 주요 실행 명령

### 데이터 수집, 전처리

| 명령 | 설명 |
|---|---|
| `python scripts/debug_webcam.py` | 웹캠으로 전처리 결과(정렬 얼굴, 입술 ROI, 5점) 확인 |
| `python scripts/record_session.py --speaker S001 --types word,other,challenge --mic "MacBook Pro"` | 챌린지 단어(5회씩), "그 외" 단어, 랜덤 챌린지를 띄우며 영상과 목소리(16kHz wav)를 함께 녹화 → `data/raw/`. 중간에 꺼지면 `--resume`으로 이어 찍기 |
| `python scripts/preprocess_videos.py` | `data/raw` 영상 → `data/processed` 발화 `.npz` (목소리 `.wav`도 함께 복사) |
| `python scripts/download_grid.py` / `grid_prepare.py` | GRID 영어 코퍼스 받기, 숫자 구간 잘라 저장 |

### ② 얼굴 인식

| 명령 | 설명 |
|---|---|
| `python scripts/eval_face.py` | `tests/fixtures/face/<사람>/*.jpg` 의 모든 사진 쌍으로 EER, 임계값 계산 → `results/face_eval/` |

### ④ 립리딩

| 명령 | 설명 |
|---|---|
| `python scripts/select_vocab.py` | 챌린지 단어 후보 비교 (입 모양 거리가 가장 가까운 쌍) |
| `python scripts/train_lipreading.py` | OLKAVS 프런트엔드 + BiGRU 단어 분류 학습 (화자 하나씩 빼서 평가) → `models/lipreading/lipreading_word_*.pt` |
| `python scripts/webcam_lipreading.py` | 웹캠 챌린지 테스트 (모델이 없으면 MAR 폴백) |
| `python scripts/eval_mar.py` | MAR 폴백 임계값 조정 |
| `python scripts/probe_frontend.py` | 프런트엔드 특징의 단어 구분력 확인 |
| `python scripts/plot_lipreading.py` / `figures_lipreading.py` | 혼동행렬, 학습 곡선, 입술 ROI 몽타주, 구조도 |

GPU 학습은 [notebooks/train_lipreading_colab.ipynb](notebooks/train_lipreading_colab.ipynb) 를 사용합니다.

### ⑤ 목소리 개인화 + 입-소리 동기

| 명령 | 설명 |
|---|---|
| `python scripts/eval_voice.py` | 목소리 개인화 같은 날 / 처음 보는 날 사람별 EER, 임계값 (단어 소리 등록 → 챌린지 소리 인증) |
| `python scripts/compare_sync.py <녹화 폴더들> --only challenge` | 입-소리 동기 방법 비교 (규칙 vs SyncNet), 더빙 공격 구별률과 임계값 후보 |
| `python scripts/enroll_user.py --user S001 --sessions <날짜_세션들>` | 얼굴 + 목소리 등록 (여러 세션을 주면 여러 날 등록) |
| `python scripts/authenticate.py --user S001 --webcam` | 웹캠 인증 데모 (`--video <챌린지 영상>`으로 녹화 영상도 가능) |

### ⑥ 점수 융합, 실시간 데모

| 명령 | 설명 |
|---|---|
| `python scripts/realtime_auth.py --user S001` | 실시간 인증 데모 (OpenCV 창). 스페이스로 시작, q로 종료. 1초 얼굴 확인 → 단어 3개 챌린지 → 결과 화면에 항목별 점수, 거부 사유, 단어별 립리딩 결과 표시 |
| `python scripts/realtime_auth.py --user S001 --actual S002 --no-update` | 평가용 시도. `--actual`에 실제 시도한 사람을 적어 감사로그에 남김 (타인 시도는 `--no-update`로 템플릿 갱신 끔) |
| `python scripts/eval_realtime.py --since 2026-12-07` | 감사로그로 본인 거부율(FRR) / 타인 통과율(FAR), 항목별 점수 분포, 거부 사유, 단어별 립리딩 정답률, 사람별 결과 |

### ⑤ 입술 개인화 (1차 시도)

| 명령 | 설명 |
|---|---|
| `python scripts/eval_personalization_digits.py --method dtw\|siamese\|ensemble` | 숫자 단위 개인화, 챌린지 길이별 EER |
| `python scripts/train_siamese.py` | 샴 인코더 학습 (batch-hard triplet loss) |
| `python scripts/cv_personalization.py` | 화자 3-fold 교차 검증, DTW vs 샴 vs 앙상블 |
| `python scripts/compare_methods.py` | 두 방법 EER 차이의 짝지은 부트스트랩 95% 구간 |
| `python scripts/eval_cross_session.py` / `eval_multi_day.py` | 다른 날 평가 (등록 조건별) |

---

## 판정 기준

임계값은 코드에 쓰지 않고 [configs/thresholds.yaml](configs/thresholds.yaml) 에서만 읽습니다.

| 항목 | 값 | 의미 |
|---|---|---|
| `face_thr` | 0.40 | 얼굴 유사도(품질 프레임 평균) 기준 |
| `face_min_thr` | 0.35 | 발화 도중 프레임별 얼굴 유사도 최솟값 기준 |
| `challenge_thr` | 0.50 | 챌린지 단어를 말했을 확률(기하평균) 기준 |
| `personal_thr` | 0.75 | 목소리 개인화 점수 기준. 실시간 데모 3명의 본인 최저(0.754)와 공격 최고(0.725) 사이 (녹화 평가의 처음 보는 날 EER 지점은 0.82) |
| `sync_thr` | 1.90 | 입-소리 동기(SyncNet 확신도) 기준. 1일차로 정하고 2일차 확인: 본인 거부 5% 미만, 더빙 공격 통과 약 10% |
| `fusion_weights` | 얼굴 0.5, 챌린지 0.3, 개인화 0.2 | 융합 점수 가중치 (목소리 개인화 결과를 보고 다시 조정 예정) |
| `valid_ratio_min` | 0.8 | 얼굴이 잡힌 프레임 비율 하한 |

거부 사유 코드 (판정 순서): `FACE_TRACKING_LOST`, `FACE_MISMATCH`, `FACE_SWITCHED`, `CHALLENGE_NOT_FOUND`, `CHALLENGE_EXPIRED`, `CHALLENGE_REUSED`, `CHALLENGE_MISMATCH`, `AV_SYNC_FAIL`, `PERSONAL_MISMATCH`

모든 항목이 게이트라서 하나라도 기준에 못 미치면 거부합니다. `fused_score`(얼굴, 챌린지, 목소리 가중합)는 감사로그와 결과 화면에 남기는 참고값이고, 입-소리 동기는 0~1 범위가 아니라서 가중합에서 뺍니다.

### 실시간 데모 실측 (잠정)

> 팀원 3명이 각자 노트북(웹캠 + 마이크, CPU)에서 측정. 본인 시도는 2026-12-14에 각자 최근 등록으로 측정했고, 타인 시도는 12-07 ~ 12-10에 측정했습니다. 판정은 위 표의 임계값(목소리 0.75) 기준이며, 0.82일 때 측정한 기록(S001 12-14 처음 7회, 타인 시도)은 저장된 점수로 0.75 기준에 맞춰 다시 판정했습니다. 시도 수가 적은 데모 수준 결과라 최종 수치가 아닙니다.

| 구분 | 시도 | 결과 |
|---|---|---|
| 본인 | 84 (S003 27, S001 37, S002 20) | 72회 통과 (본인 거부 14%). 거부 12회: 립리딩 8, 입-소리 동기 3, 얼굴 바뀜 1 |
| 타인: 다른 사람 얼굴 | 14 | 14회 모두 1초 얼굴 확인에서 거부 |
| 타인: 본인 사진 + 다른 사람 목소리 | 14 | 14회 모두 거부 |
| 타인: 다른 사람이 입 모양을 맞추고 다른 목소리 | 1 | 거부 (목소리) |

| 사람 | 본인 통과 | 얼굴 | 립리딩 (단어 정답) | 목소리 | 입-소리 동기 |
|---|---|---|---|---|---|
| S003 | 19/27 | 0.734 ~ 0.864 | 0.197 ~ 0.926 (68/78) | 0.784 ~ 0.885 | 2.18 ~ 4.42 |
| S001 | 34/37 | 0.720 ~ 0.802 | 0.466 ~ 0.952 (109/111) | 0.760 ~ 0.874 | 1.82 ~ 3.97 |
| S002 | 19/20 | 0.806 ~ 0.844 | 0.684 ~ 0.910 (60/60) | 0.843 ~ 0.911 | 1.81 ~ 3.67 |

| 항목 | 기준 | 본인 (84회) | 타인 |
|---|---|---|---|
| 얼굴 | 0.40 | 0.720 ~ 0.864 | 다른 얼굴 0.07 ~ 0.27, 사진 0.56 ~ 0.87 (사진은 얼굴만으로 못 막음) |
| 챌린지(립리딩) | 0.50 | 0.197 ~ 0.952, 단어 정답 237/249 (95%) | 0.03 ~ 0.89 |
| 목소리 | 0.75 | 0.760 ~ 0.911 (기준 미달 0회) | 0.504 ~ 0.725 |
| 입-소리 동기 | 1.90 | 1.81 ~ 4.42 (83회 중 80회 기준 이상) | 0.10 ~ 3.86 |

- 사진 공격은 얼굴 단계를 통과하지만 목소리와 입-소리 동기가 막습니다. 다만 사진 공격 2회와 입 모양 맞추기 1회는 입-소리 동기까지 통과해 **목소리만으로** 막았습니다(공격 방식 확인 중).
- 목소리 기준은 0.82에서 0.75로 낮췄습니다. 이번 본인 시도에서 목소리 거부는 없었고(0.82였다면 84회 중 12회가 목소리 기준 미달), 타인은 모두 그대로 막힙니다. 본인 최저(0.760)와 타인 최고(0.725)의 간격이 작아, 등록 녹음을 늘려 본인 점수를 올리는 것이 함께 필요합니다(S002: 등록 보강 뒤 목소리 0.754 ~ 0.873 → 0.843 ~ 0.911).
- 립리딩 모델은 소리도 함께 보므로 다른 사람이 단어를 맞게 말하면 사진이어도 단어를 맞힐 수 있습니다. 입과 소리가 맞는지는 입-소리 동기가 맡습니다.
- 본인 립리딩에서 틀린 단어 12개는 모두 "그 외"로 나왔고, "자동차" 8(모두 S003), "눈사람" 4였습니다. 본인 거부의 대부분(8/12)이 립리딩입니다.
- 입-소리 동기 거부 3회는 모두 기준 바로 아래(1.81 ~ 1.86)였습니다.
- 얼굴 점수는 사람과 카메라, 날에 따라 차이가 있었지만(0.72 ~ 0.86) 모두 기준 0.40을 넉넉히 넘었습니다.

---

## 데이터와 개인정보

- `data/`, `models/`, `results/`, 테스트 얼굴 사진(`tests/fixtures/`)은 **git에 올리지 않습니다.**
- 얼굴 등록 DB에는 **임베딩만 저장**하고 원본 이미지는 저장하지 않습니다. 목소리도 임베딩만 저장합니다. 감사로그에는 영상, 이미지, 소리를 남기지 않고, 웹캠 인증 영상은 판정 후 바로 지웁니다.
- 팀원 외 참가자 녹화는 서면 동의를 받습니다.
- 외부 데이터와 모델:
  - [GRID](https://spandh.dcs.shef.ac.uk/gridcorpus/) (영어 33명, 입술 개인화 평가)
  - OLKAVS (AI Hub, 재배포 금지, 립리딩 사전학습 가중치)
  - ECAPA-TDNN (SpeechBrain, VoxCeleb 학습): Desplanques et al., Interspeech 2020
  - SyncNet (VGG, 연구용 CC BY): Chung & Zisserman, "Out of Time: Automated Lip Sync in the Wild", ACCV 2016 Workshop

녹화 파일 규칙: `data/raw/<화자>/<날짜_세션>/<utt_type>[_<label>]_r<회차>.mp4` (목소리는 같은 이름의 `.wav`)
(예: `word_3_r1.mp4`, `word_other_r1.mp4`, `challenge_372_r1.mp4`) 자세한 규칙은 [docs/interface.md 2장](docs/interface.md) 참고.

---

## 팀

| 이름 | 담당 |
|---|---|
| 김선형 | ① 전처리, ⑤ 목소리 개인화 + 입-소리 동기 |
| 황유림 | ② 얼굴 인식, ⑥ 모델 통합, 점수 융합 |
| 이현진 | ③ 챌린지, ④ 립리딩 |
