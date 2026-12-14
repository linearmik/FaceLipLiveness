# 모듈 인터페이스 규격 (v0.9)

> 작성: 김선형 | 코드 기준: 자료형 `src/common/types.py`, 전처리 `src/preprocess/`, 개인화 `src/personalization/`

| 장 | 내용 | 담당 | 상태 |
|----|------|------|------|
| 1, 2 | 공통 규칙, 데이터 저장 구조 | 김선형 |  확정 |
| 3 | ① 전처리 | 김선형 |  확정 |
| 4 | ② 얼굴 인식 | 황유림 |  제안 |
| 5 | ③ 챌린지 | 이현진 |  제안 (v0.9 숫자 → 단어 8개, 녹화 도구에 반영됨) |
| 6 | ④ 립리딩 | 이현진 |  제안 |
| 7 | ⑤ 입술 개인화 | 김선형 |  확정 (v1 DTW) |
| 8 | ⑥ 점수 융합, 감사로그 | 황유림 |  확정 (실측은 잠정) |
| 9, 10 | 설정 파일, 인증 타임라인 | 전원 |  제안 |

## 0. 모듈 구성과 담당

| 모듈 | 폴더 | 담당 | 입력 | 출력 |
|------|------|------|------|------|
| ① 전처리 | `src/preprocess/` | 김선형 | 영상 프레임 / 영상 파일 | `FrameResult`, `Utterance` (.npz) |
| ② 얼굴 인식 | `src/face/` | 황유림 | 정렬된 얼굴 112x112 | `FaceScore` |
| ③ 챌린지 | `src/challenge/` | 이현진 | 없음 | `Challenge` |
| ④ 립리딩 | `src/lipreading/` | 이현진 | `Utterance` + `Challenge` | `LipReadResult` |
| ⑤ 입술 개인화 | `src/personalization/` | 김선형 | `Utterance` (고정 문장) | `PersonalScore` |
| ⑥ 점수 융합 | `src/fusion/` | 황유림 | ②④⑤ 결과 | `Decision` + 감사로그 |

공통 자료형은 `src/common/types.py` 한 파일에 dataclass로 정의되어 있고, 모든 모듈은 이 파일만 import 한다.

---

## 1. 공통 규칙

| 항목 | 규칙 |
|------|------|
| 이미지 색상 | OpenCV 기본인 **BGR**, `uint8`. 입술 ROI만 **흑백** `uint8` |
| 좌표 | 픽셀 좌표 `(x, y)`, 원점은 이미지 왼쪽 위, `float32` |
| 프레임레이트 | 모든 발화 데이터는 **25 fps**로 맞춰 저장 (웹캠 30 fps는 리샘플링) |
| 시간 단위 | 초(`float`), 타임스탬프는 Unix time |
| 화자 ID | 팀/지원자 `S001`부터, OLKAVS 화자 `O` + 원본 ID (예: `O00123`) |
| 임베딩 | `float32`, L2 정규화된 벡터 |
| 점수 방향 | 모든 `score`는 **높을수록 본인/정상**. 거리(distance)는 따로 필드로 둔다 |

---

## 2. 데이터 저장 구조 

```
data/                                     # git에 올리지 않음 (.gitignore)
├── raw/                                  # 원본 녹화 (외부 공유 금지)
│   └── S001/
│       └── 20261105_s1/                  # 날짜_세션
│           ├── word_3_r1.mp4             # 챌린지 단어 단독 발화 (단어 3 '지하철', 1회차)
│           ├── word_3_r1.json            # 영상별 정보 (녹화 도구가 자동 생성)
│           ├── word_3_r1.wav             # 같은 시각의 음성 (마이크 녹음 시, 0번 샘플 = 영상 첫 프레임)
│           ├── word_other_r1.mp4         # 챌린지에 없는 단어 발화 ("그 외" 클래스)
│           ├── digit_3_r1.mp4            # 예전 숫자 단독 발화 (v0.8까지, 지금은 "그 외"로 사용)
│           ├── fixed_r1.mp4              # 고정 개인 문장, 본인 문장 (1회차)
│           ├── fixed_S001_r1.mp4         # S001의 고정 문장을 따라 한 모방 발화
│           ├── challenge_3719_r1.mp4     # 랜덤 챌린지 시퀀스
│           └── meta.json                 # 조명, 안경 여부, 카메라 등
├── processed/                            # 전처리 결과 (.npz), raw와 같은 폴더 구조
│   └── S001/20261105_s1/word_3_r1.npz
└── olkavs/                               # AI Hub 원본, 재배포 금지
```

파일명 규칙: `<utt_type>[_<label>]_r<회차>.mp4`

녹화 도구: `python scripts/record_session.py --speaker S001 --fixed-text "<고정 문장>"` (기본 `--types word,other,fixed,challenge`, 단어별 5회 `--word-reps`, 그 외 단어별 1회 `--other-reps`, 표시 1.5초 `--slot-sec`)
- 모방 녹화: `python scripts/record_session.py --speaker S002 --imitate S001 --fixed-text "<S001의 문장>"` (기본 20회)
- 화면에 단어/문장을 띄우고 위 규칙대로 저장한다. 저장 영상은 거울 반전 없는 원본이다.
- 챌린지 단어 (v0.9, 이현진 확정, `configs/challenge_vocab.yaml`): 0 자동차, 1 무지개, 2 도서관, 3 지하철, 4 두부, 5 연필, 6 눈사람, 7 피아노. **번호가 곧 라벨이므로 바꾸지 않는다.**
- "그 외" 녹화 단어: 자전거, 도시락, 지우개, 연극, 눈썹, 피자, 무궁화, 우유, 바나나, 두더지 (챌린지 단어와 입 모양이 비슷한 단어 위주, 같은 파일의 `distractors`)
- 영상별 `.json`: `fps_measured`, `lead_sec`, `slot_sec`, `prompt_onsets_sec`(각 단어/문장이 화면에 뜬 시각, 영상 첫 프레임 기준 초), `prompt_durations_sec`, `prompt_texts`(화면에 띄운 글자, v0.9 추가), 챌린지는 `words`, `text`, 그 외 단어는 `text`, 고정 문장은 `text`, `owner`, `imitation`
- 전처리 시 `meta.json`(세션)과 영상별 `.json`이 합쳐져 `Utterance.meta`에 들어간다. 립리딩 구간 자르기는 `prompt_onsets_sec`를 사용한다.

발화 종류(`utt_type`)는 네 가지:
- `word`: 챌린지 단어 단독 발화 (립리딩 학습). label = 단어 번호 `"0"`~`"7"`, 챌린지에 없는 단어는 label `"other"`
- `digit`: 숫자 0~9 단독 발화 (v0.8까지의 녹화, GRID 숫자 구간). 립리딩은 "그 외"로만 쓰고, 숫자 단위 개인화 평가(7.1)는 그대로 쓴다
- `fixed`: 고정 개인 문장 (입술 개인화). 본인 문장은 label `"fixed"`, 남의 문장을 따라 한 모방 발화는 label = 문장 주인 ID (예: `"S001"`)
- `challenge`: 랜덤 단어 시퀀스 (챌린지 평가). label = 단어 번호를 이어 붙인 것 (예: `"372"`)

---

## 3. ① 전처리 (`src/preprocess/`) 

### 3.1 함수

```python
from src.preprocess import (
    process_frame,          # 프레임 1장 -> FrameResult (실시간용)
    select_quality_frames,  # FrameResult 목록 -> 얼굴 인식용 품질 프레임 최대 k장
    frames_to_utterance,    # 25fps FrameResult 목록 -> Utterance (실시간용)
    process_video,          # 영상 파일 -> Utterance (학습 데이터용)
    save_utterance, load_utterance,  # .npz 저장/불러오기
)
from src.preprocess.landmarker import FaceLandmarker
```

- `process_frame(frame_bgr, timestamp, landmarker)`: `landmarker`는 `FaceLandmarker` 인스턴스. VIDEO 모드에서는 `timestamp`가 반드시 증가해야 한다.
- `process_video(path, utt_type, label, speaker_id, meta=None)`: 영상마다 내부에서 `FaceLandmarker`를 새로 만든다.
- 일괄 변환: `python scripts/preprocess_videos.py` (`data/raw` → `data/processed`)

### 3.2 프레임 단위 결과 `FrameResult`

| 필드 | 형태 | 설명 |
|------|------|------|
| `face_found` | bool | 얼굴이 없으면 False, 나머지 필드는 None |
| `timestamp` | float | 초 |
| `bbox` | (4,) float32 | 랜드마크 외곽 x1, y1, x2, y2 |
| `landmarks` | (478, 2) float32 | MediaPipe Face Landmarker, 픽셀 좌표 |
| `kps5` | (5, 2) float32 | 얼굴 정렬용 5점 (3.4) |
| `yaw` | float | 좌우 회전 각도(도), 변환 행렬에서 근사 |
| `sharpness` | float | 정렬 얼굴 중앙(눈~입) 영역의 Laplacian 분산 |
| `aligned_face` | (112, 112, 3) uint8 | BGR, ArcFace 입력 |
| `lip_roi` | (96, 96) uint8 | 흑백 입술 ROI |
| `lip_lm` | (40, 2) float32 | 정규화된 입술 좌표 (3.5) |

### 3.3 발화 단위 결과 `Utterance` (`.npz` 한 파일 = 발화 1건)

| 키 | 형태 | 설명 |
|------|------|------|
| `roi` | (T, 96, 96) uint8 | 25 fps |
| `lip_lm` | (T, 40, 2) float32 | |
| `valid` | (T,) bool | 얼굴 검출 실패 프레임은 False |
| `fps` | float | 항상 25.0 |
| `utt_type`, `label`, `speaker_id` | str | |
| `meta` | dict (npz 안에는 JSON 문자열) | 녹화 조건, 원본 경로, 원본 fps |

- 실패 프레임은 버리지 않고 `valid=False`로 표시하고, 값은 직전 유효 프레임으로 채운다 (시간축 유지). 앞쪽 실패 구간은 첫 유효 프레임으로 채운다.
- `utt.valid_ratio`가 **0.8 미만**이면 그 발화는 무효(`utt.is_usable()`가 False). 인증 시에는 거부 사유 `"FACE_TRACKING_LOST"`.
- 리샘플링: 25 fps 각 시점에 가장 가까운 원본 프레임을 고른다 (nearest).

### 3.4 얼굴 정렬

- 5점 순서 (InsightFace 템플릿과 동일): 왼쪽 눈 중심, 오른쪽 눈 중심, 코끝, 왼쪽 입꼬리, 오른쪽 입꼬리. **좌우는 이미지 기준**이며, 코드에서 x좌표로 정렬하므로 MediaPipe 인덱스의 좌우 정의와 무관하다.
- MediaPipe 인덱스: 홍채 중심 `468`, `473` / 코끝 `1` / 입꼬리 `61`, `291`
- 정렬: ArcFace 112x112 템플릿으로 유사 변환 (`cv2.estimateAffinePartial2D`, insightface `norm_crop`과 같은 방식)
- 품질 프레임 기준 (초안): `|yaw| ≤ 20°`, `sharpness ≥ 20`을 통과한 프레임 중 선명도 상위 k=5장
- sharpness는 머리카락 영향을 빼기 위해 정렬 얼굴의 눈~입 영역만 사용한다 (웹캠 실측: 어두운 실내 정면 약 44)

### 3.5 입술 ROI와 입술 랜드마크

- **입술 ROI**: 입 중심(61, 291 중점)을 기준으로 눈선이 수평이 되도록 회전하고, 한 변 = **눈 바깥끝(33, 263) 거리 x 0.8**인 정사각형을 **96x96 흑백**으로 저장.
  모델 입력은 **88x88**: 학습 때는 랜덤 크롭, 평가와 인증 때는 중앙 크롭 (LRW 방식).
- **입술 랜드마크**: MediaPipe `FACE_LANDMARKS_LIPS`의 고유 인덱스 40개, 오름차순 (`geometry.LIP_IDX`)
  ```
  0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146, 178, 181,
  185, 191, 267, 269, 270, 291, 308, 310, 311, 312, 314, 317, 318, 321, 324, 375, 402, 405, 409, 415
  ```
- 정규화 순서:
  1. 원점 이동: 입 중심(61, 291 중점)을 (0, 0)으로
  2. 회전: 두 눈 바깥끝(33, 263)을 잇는 선이 수평이 되도록
  3. 크기: 두 눈 바깥끝 사이 거리로 나눔

---

## 4. ② 얼굴 인식 (`src/face/`) 제안

>  아래는 출발점이며 수정 가능. 입력(`FrameResult.aligned_face`, 112x112 BGR)은 확정.

```python
def embed(aligned_faces: list[np.ndarray]) -> np.ndarray          # (N, 512)
def enroll(user_id: str, aligned_faces: list[np.ndarray]) -> None # 평균 후 재정규화하여 DB 저장
def verify(user_id: str, aligned_faces: list[np.ndarray]) -> FaceScore
def identify(aligned_faces: list[np.ndarray], top_k: int = 5) -> list[tuple[str, float]]
```

| `FaceScore` 필드 | 설명 |
|------|------|
| `user_id` | |
| `similarity` | 코사인 유사도 [-1, 1], 품질 프레임 평균 |
| `min_similarity` | 발화 구간 전체에서 샘플링한 프레임 중 최솟값 |
| `passed` | |

- 등록 DB에는 **임베딩만 저장**하고 원본 이미지는 저장하지 않는다.
- `min_similarity`: 발화 도중 다른 사람으로 바뀌는 공격을 막기 위해, 챌린지 발화 구간에서 1초에 1장씩 임베딩을 뽑아 최솟값을 기록한다.
- 확인 필요: buffalo_l 인식 모델은 ResNet-50(`w600k_r50.onnx`), ResNet-100은 antelopev2(`glintr100.onnx`). MediaPipe 5점 정렬과 InsightFace 자체 검출 정렬의 정확도 비교.

---

## 5. ③ 챌린지 (`src/challenge/`) 제안

>  v0.9: 숫자 10개 → **단어 8개**. 한국어 숫자는 거의 1음절이라 입 모양이 비슷한 쌍(일/이/칠)이 많고 데이터가 적어 구별이 어려웠다. 2~3음절 단어는 입 모양 순서 자체가 특징이 되어 구별이 쉽다. 단어는 `scripts/select_vocab.py`(입 모양(비즘) 순서의 편집 거리, `src/challenge/viseme.py`)로 가장 가까운 쌍도 거리 4.0 이상이 되게 골랐다.

```python
def generate(n_words: int = 3) -> Challenge
def consume(challenge_id: str) -> Challenge   # 한 번 쓰면 재사용 불가 (재전송 공격 방지)
def pick_words(n_words: int = 3) -> list[int] # 상태 없이 단어 번호만 (녹화 도구, 웹캠 테스트)
def pick_digits(n_digits: int = 3) -> list[int]  # 예전 숫자 규칙, GRID 숫자 개인화 평가용으로만 남김
```

| `Challenge` 필드 | 설명 |
|------|------|
| `challenge_id` | uuid4, 1회용 |
| `words` | 단어 번호, 예: `[3, 7, 1]` (v0.8 `digits`에서 이름 변경) |
| `text` | 화면 표시용 한글, 예: `"삼 칠 일"` |
| `slot_sec` | 단어 하나당 표시 시간 (초안 1.5, 웹캠 측정으로 조정) |
| `created_at`, `expires_at` | 만료 = 생성 + 15초 |

- `text` 예: `"지하철 피아노 무지개"`
- 생성 제약: 같은 단어 연속 금지, 혼동 쌍은 한 챌린지에 함께 넣지 않음. 혼동 쌍 목록(`confusing_pairs`)은 `configs/challenge_vocab.yaml`에 두고 혼동행렬 분석 후 이현진이 갱신한다 (지금은 비어 있음).
- 경우의 수: 8단어 3개, 연속 금지 = 8×7×7 = 392가지, 4개면 2,744가지.
- **표시 방식 (중요)**: 단어를 한꺼번에 보여주지 않고 `slot_sec` 간격으로 **하나씩** 띄운다. 따라서 단어 i의 발화 구간은 `[t0 + i*slot_sec, t0 + (i+1)*slot_sec]`로 알 수 있고, 립리딩은 이 구간을 그대로 자른다.

---

## 6. ④ 립리딩 (`src/lipreading/`) 구현 (모델 학습 전에는 MAR 폴백)

> 아래 수정 가능. 입력(`Utterance` .npz의 `roi`, `prompt_onsets_sec`)은 확정.

```python
def predict(utt: Utterance, challenge: Challenge, t0: float, audio: AudioTrack | None = None) -> LipReadResult
```

| `LipReadResult` 필드 | 설명 |
|------|------|
| `pred_words` | 구간별 argmax 단어 번호. `8` = "그 외", MAR 폴백에서 탈락한 구간은 `-1` (v0.8 `pred_digits`) |
| `probs` | (n_words, 9) 구간별 확률. 열 0~7 단어, 열 8 "그 외" |
| `challenge_score` | 챌린지 단어 확률의 기하평균 (0~1) |
| `per_word_match` | 구간별 일치 여부 (v0.8 `per_digit_match`) |
| `passed` | `challenge_score >= challenge_thr` (`configs/thresholds.yaml`) |
| `method` | `model` 학습 모델 / `mar` 입 벌림 비율 규칙 폴백 (기본값 `model`) |

- 클래스: 챌린지 단어 8개 + **"그 외"** 1개 = 9개 (`configs/lipreading.yaml` `num_classes`). 챌린지 단어 대신 다른 말을 하면 "그 외" 확률이 올라가 `challenge_score`가 떨어진다. "그 외" 학습 데이터는 `word_other_*` 녹화와 예전 숫자 녹화(`train.digits_as_other`).
- 구간: 단어 i 는 `t0 + i*slot_sec` 에 표시되므로 `[t0 + i*slot_sec + delay_sec, + slot_sec]` (마지막 단어는 `tail_sec` 추가). 지연은 `configs/lipreading.yaml` 최상위 `delay_sec`(학습 클립도 같은 값으로 자름), 꼬리는 `predict.tail_sec`.
- 구간 클립 길이: 25 fps 기준 **35프레임** (1.4초, 2~3음절 단어용 임시값). 구간 중앙을 기준으로 자르고, 영상 밖은 양 끝 프레임으로 채운다.
- 판정은 "무엇을 말했나 맞히기"보다 **"챌린지 단어를 말했을 확률"(`challenge_score`)** 을 우선 사용한다.
- 체크포인트: `models/lipreading/lipreading_word_olkavs_av.pt` → `lipreading_word_olkavs.pt` 순서. 클래스 수가 다른 예전 숫자 모델(`lipreading_olkavs*.pt`)은 쓰지 않는다.
- 폴백: `predict.checkpoints` 가 하나도 없으면 MAR(세로 벌림/가로 폭) 시계열로 구간마다 입 열림이 1 ~ (단어 음절 수 + `extra_peaks`)번이고 변화폭이 `min_range` 이상인지 본다. 단어는 구분하지 못하므로 `challenge_score` = 통과 구간 비율. 사진/정지 영상, 말하지 않는 영상, 구간이 어긋난 재생 영상을 거르는 1차 방어.
- `predict` 는 `NotImplementedError` 를 내지 않는다 (모델이 없으면 폴백).
- 음성 (선택, `src/lipreading/audio.py`): `audio` 는 영상 0초에 맞춘 `AudioTrack(samples, sr)`. 공용 `Utterance` 에는 넣지 않고 립리딩 안에서만 다룬다.
  - 모델: 시각 프런트엔드(OLKAVS `multiview_lip.pt`) + 오디오 프런트엔드(OLKAVS `audio_visual.pt` 의 `encoder.audio_model.front`, 14.4 kHz 원본 파형 → 30 fps 512차원)를 25 fps 로 맞춰 이어 붙인 뒤 BiGRU. `configs/lipreading.yaml` `audio.enabled`.
  - 음성을 안 주면 음성 자리를 0 으로 채워 영상만으로 판정한다 (학습 때 음성을 일부러 지우는 modality dropout 으로 대비). 통합 인증(`src/auth`)은 지금처럼 `predict(utt, challenge, t0)` 로 불러도 된다.
  - MAR 폴백에 음성을 주면 단어 구간마다 목소리도 있어야 통과 (`mar.require_voice`). 입만 움직이고 소리가 없는 영상을 거른다.
  - 학습 데이터 약속: 녹화 `<이름>.mp4` 옆 `<이름>.wav` (16bit PCM, 0번 샘플 = 영상 첫 프레임). **지금 녹화 도구(`record_session.py`)는 음성을 저장하지 않으므로**, 음성으로 학습하려면 녹화 도구에 마이크 녹음 추가가 필요하다 (`src/lipreading/mic.py` 의 `MicRecorder` 를 쓰면 영상 프레임과 같은 시계로 자를 수 있다).

---

## 7. ⑤ 입술 개인화 (`src/personalization/`)

```python
from src.personalization.dtw import DTWPersonalizer

model = DTWPersonalizer(threshold=0.5)
model.enroll(user_id, utts)            # 고정 문장 5회 (최소 2회)
result = model.score(user_id, utt)     # -> PersonalScore
model.save(path); DTWPersonalizer.load(path)
```

| `PersonalScore` 필드 | 설명 |
|------|------|
| `distance` | v1: 등록 템플릿들과의 DTW 거리 중 최솟값 / v2: 샴 임베딩 거리 |
| `score` | 0~1, 높을수록 본인 (아래 정의) |
| `passed` | `score >= threshold` |
| `method` | `"dtw"` / `"siamese"` / `"ensemble"` |

- 입력 특징 v1: `lip_lm` (T, 40, 2) → (T, 80). `prompt_onsets_sec`가 있으면(녹화 도구 영상) 숫자가 뜨기 전 준비 구간을 자르고, 입 안쪽 벌림(13, 14번 점)이 움직이는 구간만 앞뒤 3프레임 여유를 두고 남긴다(GRID 단어 구간과 길이를 맞추기 위해). `valid=False` 프레임은 뺀다.
- DTW: 프레임 간 유클리드 거리, Sakoe-Chiba 밴드 30%, 누적 거리를 (n + m)으로 나눠 길이 정규화.
- score: 등록 발화끼리의 DTW 거리 중앙값을 `ref`(그 사람의 평소 흔들림)로 두고 `score = ref / (ref + d)`. 템플릿과 같으면 1, 평소 흔들림만큼 떨어지면 0.5, 멀어질수록 0. (v0.6까지는 `clip(2·ref/(ref+d), 0, 1)`이었는데, 1에서 잘리면서 본인과 타인 점수가 같은 값으로 뭉쳐 v0.7에서 바꿈)
- 평가: `python scripts/eval_personalization.py` → 사람별, 전체 EER 표 + `results/personalization/scores.csv`, `score_hist.png`. 임계값은 여기서 나온 EER 지점을 기준으로 `configs/thresholds.yaml`에 넣는다.
- 지표 함수는 `src/common/metrics.py` (`eer`, `far_frr`)를 공용으로 쓴다.
- 숫자 단위 템플릿(선택 기능)도 같은 클래스를 `utt_type="digit"` 발화로 재사용

### 7.1 숫자 단위 개인화 평가 (GRID)

- 사용자 키: `"<화자>:<숫자>"` (예: `"G07:3"`). 숫자마다 등록 3회로 템플릿을 만든다.
- 데이터 준비: `python scripts/grid_prepare.py --videos <GRID 폴더>` → GRID 영상을 전처리하고 `.align`의 숫자 단어 구간(앞뒤 2프레임 여유)만 잘라 `data/grid/processed/G07/digit_3_<원본ID>.npz`로 저장. GRID 화자 ID는 `G` + 번호 (s7 → `G07`).
- 평가: `python scripts/eval_personalization_digits.py --seq-len 1,2,3,4,5` → 숫자 1개 단위 EER(숫자별, 전체)과 랜덤 챌린지 길이별(`pick_digits` 규칙) 점수 평균 EER, 화자 부트스트랩 95% 구간, 길이별 EER 그래프. 타인 표본은 "같은 숫자를 말한 다른 화자"(흉내 내지 않은 타인).
- 같은 평가 스크립트를 `--data data/processed`로 우리 녹화 숫자 데이터에도 쓸 수 있다.
- v0.9: 챌린지는 단어로 바뀌었지만 `pick_digits`(예전 숫자 규칙)는 이 평가를 위해 그대로 남겼다. 우리 녹화의 단어 단위 개인화가 필요하면 `word_<번호>_r*` 발화로 같은 방식을 적용할 수 있다.

### 7.2 입술 개인화 v2: 샴 네트워크 (`src/personalization/siamese.py`)

- 입력: `lip_lm` (T, 80) + 프레임 간 변화량 (T, 80) = (T, 160), 학습 화자 기준 표준화
- 인코더: 1D CNN 3층 → 시간축 평균, 표준편차 풀링 → 64차원 L2 정규화 임베딩. 패딩 프레임은 매 층마다 0으로 막는다.
- 학습: `python scripts/train_siamese.py` → 같은 숫자를 말한 발화끼리 batch-hard triplet loss (같은 사람 가깝게, 다른 사람 멀게). 말하는 속도, 앞뒤 프레임, 잡음 증강.
- 화자 분리: 학습 화자 70%, 평가 화자 30%를 겹치지 않게 나누고 `models/siamese_lip.split.json`에 저장. 평가는 반드시 `--speakers test`.
- 사용법은 DTW와 같다: `SiamesePersonalizer(model_path).enroll(...)`, `.score(...)` → `PersonalScore(method="siamese")`. 등록 발화 임베딩 평균과 코사인 유사도, score = (cos + 1) / 2.
- 비교: `eval_personalization_digits.py --method dtw --speakers test` vs `--method siamese --speakers test` (같은 평가 화자)
- 교차 검증: `python scripts/cv_personalization.py` → 화자를 3묶음으로 나눠 샴을 3번 학습하고, 모든 화자를 한 번씩 "처음 보는 사람"으로 DTW와 샴을 비교. 두 방법은 같은 시드로 같은 타인 표본과 챌린지를 사용. 결과는 `results/personalization_cv/` (summary.csv, eer_vs_length.png). 보고서 수치는 이 결과를 쓴다.
- 방법 간 차이: `python scripts/compare_methods.py` → 저장된 교차 검증 점수로 EER 차이(DTW - 샴)와 화자 단위 짝지은 부트스트랩 95% 구간. 구간이 0보다 크면 개선이 우연이 아님.
- 다른 데이터(한국어 녹화)에 쓸 최종 모델: `train_siamese.py --test-ratio 0 --out models/siamese_lip_all.pt` (GRID 33명 전원 학습). 평가 시 화자 이름이 학습 화자와 겹칠 때만 경고.

### 7.3 다른 날 변화 보완 (v0.9)

다른 날 녹화(S001 11-13 → 11-23)에서 샴이 크게 흔들려서 세 가지를 추가했다. 모두 옵션이라 기존 결과는 그대로 재현된다.

- 가장 가까운 템플릿: `SiamesePersonalizer(model_path, template="nearest")`. 등록 임베딩 평균 대신 등록 발화 각각과 비교해 가장 높은 코사인을 쓴다(DTW와 같은 방식). 스크립트 옵션 `--template nearest`. 템플릿 파일은 사용자당 여러 줄로 저장되고, 예전(평균) 파일도 그대로 읽힌다.
- 모양 증강: `train_siamese.py --geo-aug`, `cv_personalization.py --geo-aug`. 학습 때 입 움직임 크기(세로 0.75~1.25배, 가로 0.85~1.15배), 기본 입 모양 크기(0.95~1.05배), 기울기(±4.6도)를 무작위로 바꾼다. 23일 영상의 입 폭 +4%, 입 벌림 -14% 같은 날마다의 변화를 흉내 낸다. 체크포인트 `meta`에 `geo_aug` 기록.
- 앙상블 (`src/personalization/ensemble.py`, `method="ensemble"`): DTW와 샴 점수를 각각 "타인 평균 = 0, 본인 평균 = 1"로 맞춘 뒤 가중 평균(기본 DTW 0.5), 시그모이드로 0~1에 놓는다(타인 평균 0.05, 본인 평균 0.95). `src/fusion/`의 얼굴, 챌린지, 개인화 융합과는 별개로, 개인화 점수 하나를 만드는 단계다.
  - 보정값: `cv_personalization.py`가 fold마다 다른 fold 점수로만 보정해 앙상블을 평가하고(평가 화자 정보가 새지 않게), 전체 점수로 만든 보정값을 `results/personalization_cv/ensemble_calib.json`에 저장한다. 한국어 평가는 이 파일을 쓴다(`--calib`).
- 기본 개인화 모델: `from src.personalization import load_default_personalizer` → `configs/personalization.yaml`의 `model`(현재 `ensemble`, 증강 샴 `models/siamese_lip_all_geo.pt` + 가장 가까운 템플릿 + 보정값 `models/ensemble_calib.json`)로 만들고, 임계값은 `thresholds.yaml`의 `personal_thr`. 등록 템플릿 저장은 `.save("data/enrolled/lip.npz")` → `lip_dtw.npz`, `lip_siamese.npz` 두 파일, 불러오기는 `.load_templates(같은 경로)`.
- DTW 특징 옵션: `dtw.feat: posvel` (configs/personalization.yaml) 또는 스크립트 `--dtw-feat posvel` → 좌표에 변화량을 붙이고 샴 체크포인트의 `mu`, `sd`로 표준화(교차 검증에서는 fold 학습 화자 기준). 기본값 `pos`는 기존과 같다.
- 템플릿 갱신: `add_templates(user_id, utts, max_templates=10)` (DTW, 샴 `nearest`, 앙상블). 처음 등록분은 항상 남기고 추가분은 오래된 것부터 교체, DTW `ref`는 다시 계산. 저장 파일에 처음 등록 개수(`n_base`)가 들어간다.
- 다른 날 평가: `python scripts/eval_cross_session.py --speaker S001 --sessions 20261113_s1,20261123_s1` → 등록 조건 ①첫날만 ②다른 날만 ③섞어서 3개 ④섞어서 6개 × 테스트 날짜별 3자리 EER, 본인 평균, 본인 거부율(타인 통과 5% 기준). 방법은 dtw, siamese, siamese_nearest, ensemble.

---

## 7.4 통합 인증 (`src/auth/`) 확정 (임시 판정 포함)

```python
from src.auth import Authenticator
auth = Authenticator()                                   # 개인화 = load_default_personalizer(), 템플릿 data/enrolled/lip.npz
auth.enroll(user_id, {숫자: [Utterance, ...]}, 정렬된 얼굴 목록)
decision, updated = auth.authenticate(user_id, utt, frames, challenge, onsets, durations, challenge_error)
```

- 흐름: 얼굴(`face_samples`: 품질 상위 5장 + 1초에 1장 → `src.face.verify`) → 챌린지 오류 코드 → `split_challenge`로 숫자 구간 [표시 시각 i, 다음 표시 시각) + 반응 지연(마지막은 표시 시간 + 꼬리 0.5초)을 잘라 숫자별 개인화 점수 평균 → 립리딩(`NotImplementedError`면 건너뛰고 `scores["skipped"]`에 기록) → 판정 → 템플릿 갱신 → 감사로그(`data/enrolled/audit.sqlite`).
- 판정과 감사로그는 `src/fusion/`(8장)으로 옮겼다. `pipeline.py`는 `from src.fusion import decide, log_decision`만 쓴다.
- 템플릿 갱신 조건: 통과 + 얼굴 유사도 ≥ `face_thr + face_margin` + 개인화 점수 ≥ `personal_thr + personal_margin` (configs/personalization.yaml `update`). 남의 영상이 템플릿에 섞이지 않게 기준을 판정보다 높게 둔다.
- 스크립트:
  - 등록 `python scripts/enroll_user.py --user S001 --sessions 20261113_s1,20261123_s1`
  - 인증 `python scripts/authenticate.py --user S001 --webcam` 또는 `--video data/raw/S001/<세션>/challenge_372_r1.mp4 --no-update`. 웹캠 인증 영상은 임시 폴더에만 두고 지운다.
  - 챌린지 영상 평가 `python scripts/eval_challenge_clips.py` → 숫자 1개 영상으로 등록, 이어 말한 챌린지 영상으로 채점, 반응 지연별 EER.

## 7.5 개인화 v3: 목소리 + 입-소리 동기 (`src/voice/`) 확정

입술 개인화는 처음 보는 날 약 20%로 떨어져(7.3), 개인화를 **목소리**로 바꾸고 입술은 **입-소리 동기 검사**(더빙 공격 대응)에 쓴다. 입술 방법은 `configs/personalization.yaml`의 `model`을 `dtw`/`ensemble`로 바꾸면 그대로 쓸 수 있다.

### 결과 (팀 3명, 12/2와 12/7 다른 방, 맥북 내장 마이크)
| | 같은 날 | 처음 보는 날 (다른 방) |
|---|---|---|
| 목소리 EER (사람별 평균) | 0.0% | 0.2% |
| 입-소리 동기 (SyncNet, 챌린지, 다른 사람 소리 구별률) | 97% (1일차) | 98% (2일차) |

- `personal_thr: 0.75` (목소리. 녹화 평가의 처음 보는 날 EER 지점은 0.82였지만, 실시간 데모 3명에서 본인 최저 0.754, 공격 최고 0.725라 그 사이로 조정), `sync_thr: 1.90` (SyncNet 확신도, 1일차 본인 거부 5% 지점, 2일차에서 확인: 본인 거부 5% 미만, 더빙 통과 약 10%)

### 모델 (git 제외, `python scripts/download_models.py`로 미리 받기)
- `models/ecapa/`: SpeechBrain ECAPA-TDNN (VoxCeleb, 192차원). Hugging Face에서 받음
- `models/syncnet_v2.model`: SyncNet (약 52MB). VGG 사이트, 실패하면 Hugging Face 사본. 둘 다 안 되면 다른 컴퓨터의 파일을 복사

### 녹음
- `record_session.py`, `authenticate.py --webcam`이 영상과 함께 16kHz 모노 `.wav` 저장. `.json`에 `audio_sr`, `audio_offset_sec`(소리 시작 시각 - 영상 첫 프레임 시각). 전처리 시 `.wav`도 `data/processed`에 복사
- 소리를 영상 0초에 맞출 때: `src.voice.align_to_video(audio, sr, offset)` (립리딩의 `shift_to_video`와 같은 방식)

### 쓰는 법 (통합에서 부를 함수)
```python
from src.personalization import load_default_personalizer
from src.voice import crop, align_to_video
from src.voice.syncnet import crops_array, lip_feats, aud_feats, conf_from_feats

voice = load_default_personalizer()            # model: voice -> VoicePersonalizer (ECAPA)
voice.enroll("S001", [단어 영상 소리, ...])      # 16kHz float32 배열 목록. 단어 소리는 이어 붙여 3초 덩어리로 임베딩
voice.save("data/enrolled/voice.npz"); voice.load_templates("data/enrolled/voice.npz")
ps = voice.score("S001", 챌린지 소리)          # PersonalScore(method="voice"), score = (cos + 1) / 2 >= personal_thr

# 입-소리 동기: 영상은 process_video_full(..., sync_crops=True) 로 얼굴 224x224 를 함께 받아야 함
crops = crops_array(frames)                     # (T, 224, 224, 3)
conf, offset = conf_from_feats(lip_feats(crops), aud_feats(audio, sr, audio_offset, len(crops)), start_frame)
# conf >= sync_thr 면 통과, 아니면 AV_SYNC_FAIL
```
- 사용자 키는 `"S001"`(단어 구분 없음, 말한 내용과 무관). 챌린지 소리는 첫 단어 표시 0.2초 전부터 끝까지(`Authenticator.speech_audio`)
- 위 과정을 묶은 것이 `src/auth/pipeline.py`의 `Authenticator`(7.4). 판정(`decide.py`)만 ⑥ 융합으로 바꾸면 된다. `Decision.scores`에 `personal`, `personal_method`, `sync`가 들어간다
- 소리가 없으면 `PERSONAL_MISMATCH`, `AV_SYNC_FAIL`로 거부

### 평가 스크립트
- `eval_voice.py`: 목소리 같은 날, 처음 보는 날 사람별 EER과 임계값 (단어 소리 등록 → 챌린지 소리 인증)
- `compare_sync.py <녹화 폴더들> --only challenge`: 동기 방법 비교(규칙 vs SyncNet), 더빙 구별률과 임계값 후보

### 한계
- 참가자 3명, 같은 기기. 소음 환경(카페)에서는 점수가 떨어짐
- 녹음 재생과 AI 목소리 복제는 목소리 점수만으로 못 막는다. 랜덤 단어(립리딩)와 입-소리 동기로 막는 구조이고, 위조 음성 전용 탐지는 범위 밖

## 8. ⑥ 점수 융합 (`src/fusion/`) 확정 (실측은 잠정)

```python
from src.fusion import decide, face_gate, fused_score, log_decision, reason_text
d = decide(face, lip, personal, thr, valid_ratio=1.0, challenge_error=None, sync=None, require_sync=False)
reasons = face_gate(face, thr, valid_ratio)          # 챌린지 전 1초 얼굴 확인에서 바로 거부할 때
log_decision(db_path, user_id, challenge_id, d, templates_updated=False, mode="1:1", actual_user=None)
```

| `Decision` 필드 | 설명 |
|------|------|
| `accepted` | 최종 통과 여부 (거부 사유가 하나도 없을 때) |
| `reasons` | 거부 사유 코드 목록 (아래 판정 순서대로 정렬) |
| `scores` | `face`, `face_min`, `challenge`, `challenge_pred`, `challenge_method`, `personal`, `personal_method`, `sync`, `skipped`. 통합 인증이 `challenge_words`, `challenge_word_probs`(단어별 정답 확률)를 덧붙임 |
| `fused_score` | 얼굴, 챌린지, 목소리 점수의 가중합 (`fusion_weights`, 없는 점수는 빼고 가중치를 다시 나눔). 판정에는 쓰지 않는 참고값 |

판정 순서 (거부 사유 코드, `reason_text(code)`로 화면 문구). 모든 항목이 게이트다.
1. `FACE_TRACKING_LOST`: 얼굴이 잡힌 프레임 비율 < `valid_ratio_min`
2. `FACE_MISMATCH`: 얼굴 유사도 < `face_thr`
3. `FACE_SWITCHED`: 프레임별 최소 유사도 < `face_min_thr`
4. `CHALLENGE_NOT_FOUND` / `CHALLENGE_EXPIRED` / `CHALLENGE_REUSED`: 챌린지 오류
5. `CHALLENGE_MISMATCH`: 챌린지 단어 정답 확률의 기하평균 < `challenge_thr`
6. `AV_SYNC_FAIL`: 입-소리 동기 < `sync_thr` (소리가 필요한 설정에서 소리가 없어도 거부)
7. `PERSONAL_MISMATCH`: 목소리 개인화 점수 < `personal_thr`

입-소리 동기(SyncNet 확신도)는 0~1 범위가 아니라서 `fused_score`에 넣지 않고 게이트로만 쓴다.

### 감사로그 (SQLite `audit_log` 테이블, `data/enrolled/audit.sqlite`)

| 컬럼 | 타입 | 설명 |
|------|------|------|
| `id` | INTEGER | PK |
| `ts` | REAL | 시각 |
| `user_id` | TEXT | 시도한 ID |
| `mode` | TEXT | `"1:1"` / `"1:N"` |
| `challenge_id` | TEXT | 1초 얼굴 확인에서 거부되면 `"-"` |
| `face_sim`, `face_min` | REAL | 얼굴 유사도, 프레임별 최소값 |
| `challenge_score` | REAL | |
| `personal_score` | REAL | |
| `sync_score` | REAL | |
| `fused_score` | REAL | |
| `accepted` | INTEGER | 0/1 |
| `reasons` | TEXT | 쉼표 구분 |
| `templates_updated` | INTEGER | 템플릿 갱신 여부 |
| `actual_user` | TEXT | 평가용, 실제 시도한 사람 (`realtime_auth.py --actual`) |
| `challenge_method` | TEXT | 립리딩 방법 (모델 / MAR 폴백) |
| `challenge_words`, `challenge_pred` | TEXT | 챌린지 단어 번호, 예측 번호 (쉼표 구분, 8 = 그 외) |
| `challenge_word_probs` | TEXT | 단어별 정답 확률 (쉼표 구분) |

예전 DB는 처음 기록할 때 없는 컬럼을 `ALTER TABLE ADD COLUMN`으로 추가한다. 영상, 이미지, 소리는 로그에 저장하지 않는다.

### 8.1 실시간 데모 (`scripts/realtime_auth.py`)

- 흐름: 스페이스 → 1초 얼굴 확인(`face_gate`, 실패하면 챌린지 없이 거부하고 기록) → 단어 3개를 1.5초 간격으로 표시(앞 0.5초, 끝 1.0초 여유)하며 영상과 소리 녹화 → 프레임을 25fps로 맞춰 발화 하나로 묶음 → `Authenticator.authenticate` → 결과 화면(항목별 점수, 거부 사유, 단어별 립리딩 결과, 처리 시간).
- 카메라 읽기와 프레임 전처리는 스레드로 나눠 촬영 중 프레임이 밀리지 않게 하고, 촬영이 끝나면 녹음을 바로 멈춘다.
- 평가: `--actual`로 실제 시도한 사람을 남기고 `scripts/eval_realtime.py`로 FRR/FAR, 항목별 분포, 단어별 립리딩 정답률을 본다. 2026-12-07 잠정 실측(본인 13회, 타인 12회)은 README "실시간 데모 실측" 참고.

---

## 9. 설정 파일 (`configs/thresholds.yaml`) 제안

```yaml
face_thr: 0.40          # 유림: buffalo_l 검증셋에서 조정
face_min_thr: 0.30
challenge_thr: 0.50     # 현진: 단어 모델 검증셋에서 조정
personal_thr: 0.50      # 선형: DTW/샴 검증셋에서 조정
fusion_weights: {face: 0.5, challenge: 0.3, personal: 0.2}
valid_ratio_min: 0.8
```

임계값은 코드에 직접 쓰지 않고 항상 이 파일에서 읽는다.

---

## 10. 인증 1회 타임라인 (목표 6초 이내, 단어 3개면 약 7.5초) 제안

| 시간 | 화면 | 처리 |
|------|------|------|
| 0.0 ~ 1.0s | "카메라를 봐 주세요" | 품질 프레임 수집, ② 얼굴 게이트 |
| 1.0 ~ 3.0s | 고정 개인 문장 표시 | ⑤ 개인화용 발화 녹화 |
| 3.0 ~ 7.5s | 단어 3개를 1.5초 간격으로 하나씩 표시 | ④ 립리딩용 발화 녹화, 얼굴 1초 1장 |
| 7.5s ~ | 결과 표시 | ⑥ 융합, 감사로그 |

---

## 11. 미정 사항 (회의에서 결정)

- [ ] 챌린지 길이: 단어 3개 (약 7.5초, 392가지) vs 4개 (약 9초, 2,744가지). 단어 표시 시간(`slot_sec` 1.5초)을 줄일 수 있는지 웹캠으로 측정
- [ ] 고정 개인 문장: 사용자가 정하나, 시스템이 문장 목록에서 배정하나
- [ ] MediaPipe 5점 정렬 vs InsightFace 자체 검출 정렬 (유림 비교 실험 후 결정)
- [ ] 품질 프레임 기준값 (yaw, sharpness), 입술 ROI 배율(0.8)

## 변경 이력

| 버전 | 날짜 | 내용 | 작성 |
|------|------|------|------|
| v0.1 | 2026-11-02 | 초안, 전처리 v0 코드와 함께 작성 | 김선형 |
| v0.2 | 2026-11-02 | sharpness를 얼굴 중앙 영역으로 계산, 최소 기준 100 → 20 | 김선형 |
| v0.3 | 2026-11-02 | 녹화 도구, 영상별 .json(prompt_onsets_sec) 추가 | 김선형 |
| v0.4 | 2026-11-02 | 모방 발화 파일명 규칙, DTW 개인화 v1, EER 평가 | 김선형 |
| v0.5 | 2026-11-06 | 장별 상태 표시 (구현된 부분 확정, 다른 모듈은 제안) | 김선형 |
| v0.6 | 2026-11-11 | 숫자 단위 개인화 평가, GRID 준비 스크립트 (7.1) | 김선형 |
| v0.7 | 2026-11-12 | 개인화 score 정의 변경(1에서 자르지 않음), 챌린지 길이별 평가 | 김선형 |
| v0.8 | 2026-11-13 | 입술 개인화 v2 샴 네트워크 (7.2) | 김선형 |
| v0.9 | 2026-11-23 | 가장 가까운 템플릿, 모양 증강, DTW+샴 앙상블, 다른 날 평가 (7.3) | 김선형 |
| v1.0 | 2026-11-23 | 통합 인증 src/auth (7.4), 템플릿 갱신, DTW posvel 특징 | 김선형 |
| v1.1 | 2026-11-30 | 챌린지 숫자 → 단어 8개 + 립리딩 "그 외" 클래스. `Challenge.digits`→`words`, `LipReadResult.pred_digits`/`per_digit_match`→`pred_words`/`per_word_match`, `utt_type="word"`, 녹화 `prompt_texts`, `slot_sec` 1.5 (2, 5, 6, 9, 10장) | 이현진 |
| v1.2 | 2026-11-30 | 개인화를 목소리로 변경, 입-소리 동기 검사 (7.5), 통합 인증을 단어 챌린지에 맞춤 | 김선형 |
| v1.3 | 2026-12-07 | 7.5 확정: SyncNet, 임계값(목소리 0.82, 동기 1.9), 2일 평가 결과, 통합에서 부를 함수 | 김선형 |
| v1.4 | 2026-12-07 | 점수 융합 src/fusion 확정 (8장: 판정 순서, CHALLENGE_NOT_FOUND / AV_SYNC_FAIL 추가, 감사로그 컬럼), 실시간 데모와 평가 (8.1) | 황유림 |
