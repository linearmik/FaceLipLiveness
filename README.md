**얼굴 인식 + 랜덤 단어 립리딩 챌린지로 본인 확인과 위조 공격을 함께 막는 인증 시스템**

Face recognition with a random lip-reading challenge for liveness & anti-spoofing.

얼굴만 보는 인증은 사진이나 미리 녹화한 영상으로 뚫릴 수 있습니다. 이 프로젝트는 화면에 **매번 다르게 뽑은 단어**를 하나씩 띄우고, 사용자가 그 단어를 말하는 입 모양과 목소리를 함께 확인합니다.

| 막으려는 공격 | 막는 방법 |
|---|---|
| 다른 사람 얼굴 | ② 얼굴 인식 (ArcFace 임베딩 유사도) |
| 사진, 정지 영상 | ④ 립리딩: 입이 움직이지 않으면 탈락 |
| 미리 녹화한 영상 재생 | ③ 챌린지: 단어 순서가 매번 바뀌고 한 번만 쓸 수 있음 |
| 다른 말을 하며 입만 맞춤 | ④ 립리딩: 챌린지 단어가 아니면 "그 외"로 분류되어 탈락 |
| 발화 도중 다른 사람으로 바뀜 | ② 발화 구간의 프레임별 얼굴 유사도 최솟값 확인 |
| 다른 사람이 입 모양 흉내 | ⑤ 개인화: 입술 움직임 패턴과 목소리(예정)로 본인 확인 |

---

## 인증 흐름

```mermaid
flowchart LR
    A[웹캠 영상] --> B[① 전처리<br/>얼굴 정렬, 입술 ROI, 입술 좌표]
    C[③ 챌린지<br/>랜덤 단어 생성] -->|단어를 1.5초 간격으로 하나씩 표시| A
    B --> D[② 얼굴 인식<br/>FaceScore]
    B --> E[④ 립리딩<br/>LipReadResult]
    B --> F[⑤ 입술 + 목소리 개인화<br/>PersonalScore]
    M[마이크 음성] -.->|예정| F
    C --> E
    D --> G[⑥ 점수 융합<br/>Decision + 감사로그]
    E --> G
    F --> G
```

1. **얼굴 확인:** 카메라를 보는 동안 품질 좋은 프레임을 골라 등록된 얼굴과 비교합니다.
2. **챌린지 발화:** 화면에 단어 3개가 1.5초 간격으로 하나씩 뜨고, 사용자는 뜨는 대로 따라 말합니다.
3. **판정:** 얼굴 점수, 챌린지 단어를 말했을 확률, 개인화 점수(입술 움직임 + 목소리)를 합쳐 통과 여부와 거부 사유를 냅니다. 목소리 인식이 추가되면 개인화 점수의 비중을 높일 예정입니다.

---

## 모듈 구성

| 모듈 | 폴더 | 담당 | 상태 | 내용 |
|---|---|---|---|---|
| ① 전처리 | `src/preprocess/` | 김선형 | ✅ 완료 | MediaPipe 478점 → 얼굴 112×112 정렬, 입술 ROI 96×96 흑백, 입술 좌표 40점 정규화, 25fps 리샘플, 품질 프레임 선택 |
| ② 얼굴 인식 | `src/face/` | 황유림 | ✅ 구현 | InsightFace buffalo_l(ResNet-50) 512차원 임베딩, 등록 / 1:1 검증 / 1:N 식별. 원본 이미지 없이 임베딩만 저장 |
| ③ 챌린지 | `src/challenge/` | 이현진 | ✅ 완료 | 단어 8개 중 랜덤 3개, 1회용 uuid, 15초 만료, 같은 단어 연속 금지, 혼동 쌍 분리. 단어는 입 모양(비즘) 거리로 선정 |
| ④ 립리딩 | `src/lipreading/` | 이현진 | 🟡 구현, 학습 중 | OLKAVS 시각(3D-CNN + ResNet-18) + 음성 프런트엔드 + BiGRU, 단어 8개 + "그 외" 분류기. 학습 모델이 없으면 입 벌림(MAR) 규칙으로 대신 판정 |
| ⑤ 입술 + 목소리 개인화 | `src/personalization/` | 김선형 | ✅ 입술 구현<br/>⏳ 목소리 예정 | 입술: v1 DTW, v2 샴 네트워크(1D CNN, triplet loss). GRID 데이터로 화자 단위 교차 검증<br/>목소리: 챌린지 발화 음성으로 화자 인식을 추가하고, 융합에서 개인화 비중을 높일 예정 |
| ⑥ 점수 융합 | `src/fusion/` | 황유림 | ⏳ 예정 | 판정 순서와 거부 사유 코드, 가중 결합 점수, SQLite 감사로그 |

공통 자료형(`FrameResult`, `Utterance`, `FaceScore`, `Challenge`, `LipReadResult`, `PersonalScore`, `Decision`)은 `src/common/types.py` 한 파일에 정의되어 있고, 모든 모듈이 이 파일만 import 합니다. 모듈별 입력, 출력 규격은 **[docs/interface.md](docs/interface.md)** 에 있습니다.

---

## 폴더 구조

```
configs/                 설정과 임계값 (코드에 숫자를 직접 쓰지 않고 여기서 읽음)
├── thresholds.yaml      판정 임계값, 융합 가중치
├── face.yaml            얼굴 모델, 품질 프레임 기준, 경로
├── lipreading.yaml      립리딩 모델, 학습, 반응 지연, MAR 폴백
├── personalization.yaml 입술 개인화 (DTW / 샴)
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
└── personalization/     ⑤ 입술 개인화 base / dtw / siamese / train / evaluate
scripts/                 실행 진입점 (로직 없이 src 함수 호출)
notebooks/               Colab GPU 립리딩 학습 노트북
tests/                   pytest 단위 테스트
data/ models/ results/   (git 제외) 데이터, 모델 가중치, 실험 결과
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
| `python scripts/record_session.py --speaker S001 --fixed-text "<문장>"` | 챌린지 단어(5회씩), "그 외" 단어, 고정 문장, 랜덤 챌린지를 띄우며 녹화 → `data/raw/` |
| `python scripts/preprocess_videos.py` | `data/raw` 영상 → `data/processed` 발화 `.npz` |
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

### ⑤ 입술 개인화

| 명령 | 설명 |
|---|---|
| `python scripts/eval_personalization.py` | 고정 문장 DTW 개인화 EER |
| `python scripts/eval_personalization_digits.py --method dtw\|siamese` | 숫자 단위 개인화, 챌린지 길이별 EER |
| `python scripts/train_siamese.py` | 샴 인코더 학습 (batch-hard triplet loss) |
| `python scripts/cv_personalization.py` | 화자 3-fold 교차 검증, DTW vs 샴 |
| `python scripts/compare_methods.py` | 두 방법 EER 차이의 짝지은 부트스트랩 95% 구간 |

---

## 판정 기준

임계값은 코드에 쓰지 않고 [configs/thresholds.yaml](configs/thresholds.yaml) 에서만 읽습니다.

| 항목 | 값 | 의미 |
|---|---|---|
| `face_thr` | 0.40 | 얼굴 유사도(품질 프레임 평균) 기준 |
| `face_min_thr` | 0.35 | 발화 도중 프레임별 얼굴 유사도 최솟값 기준 |
| `challenge_thr` | 0.50 | 챌린지 단어를 말했을 확률(기하평균) 기준 |
| `personal_thr` | 0.50 | 입술 개인화 점수 기준 |
| `fusion_weights` | 얼굴 0.5, 챌린지 0.3, 개인화 0.2 | 융합 점수 가중치 (목소리 인식 추가 후 개인화 비중을 높여 다시 조정 예정) |
| `valid_ratio_min` | 0.8 | 얼굴이 잡힌 프레임 비율 하한 |

거부 사유 코드: `FACE_TRACKING_LOST`, `FACE_MISMATCH`, `FACE_SWITCHED`, `CHALLENGE_EXPIRED`, `CHALLENGE_REUSED`, `CHALLENGE_MISMATCH`, `PERSONAL_MISMATCH`

---

## 데이터와 개인정보

- `data/`, `models/`, `results/`, 테스트 얼굴 사진(`tests/fixtures/`)은 **git에 올리지 않습니다.**
- 얼굴 등록 DB에는 **임베딩만 저장**하고 원본 이미지는 저장하지 않습니다. 감사로그에도 영상, 이미지는 남기지 않습니다.
- 팀원 외 참가자 녹화는 서면 동의를 받습니다.
- 외부 데이터: [GRID](https://spandh.dcs.shef.ac.uk/gridcorpus/) (영어 33명, 입술 개인화 평가), OLKAVS (AI Hub, 재배포 금지, 립리딩 사전학습 가중치)

녹화 파일 규칙: `data/raw/<화자>/<날짜_세션>/<utt_type>[_<label>]_r<회차>.mp4`
(예: `word_3_r1.mp4`, `word_other_r1.mp4`, `challenge_372_r1.mp4`, `fixed_S001_r2.mp4`) 자세한 규칙은 [docs/interface.md 2장](docs/interface.md) 참고.

---

## 팀

| 이름 | 담당 |
|---|---|
| 김선형 | ① 전처리, ⑤ 입술 + 목소리 개인화, 인터페이스 문서 |
| 황유림 | ② 얼굴 인식,  ⑥ 모델 통합, 점수 융합 |
| 이현진 | ③ 챌린지, ④ 립리딩 |