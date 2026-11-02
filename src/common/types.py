"""모듈 간 공통 자료형 (docs/interface.md 와 1:1 대응).

모든 모듈은 이 파일의 자료형으로만 데이터를 주고받는다.
형식을 바꿀 때는 docs/interface.md 의 버전과 변경 이력도 함께 수정한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

TARGET_FPS = 25.0
UTT_TYPES = ("digit", "fixed", "challenge")


# ---------------------------------------------------------------- ① 전처리
@dataclass
class FrameResult:
    """프레임 1장의 전처리 결과. 얼굴이 없으면 face_found=False, 나머지는 None."""

    face_found: bool
    timestamp: float
    bbox: np.ndarray | None = None          # (4,) x1, y1, x2, y2 (픽셀)
    landmarks: np.ndarray | None = None     # (478, 2) 픽셀 좌표
    kps5: np.ndarray | None = None          # (5, 2) 왼눈, 오른눈, 코, 왼입꼬리, 오른입꼬리 (이미지 기준)
    yaw: float | None = None                # 좌우 회전 각도 (도)
    sharpness: float | None = None          # 정렬 얼굴의 Laplacian 분산
    aligned_face: np.ndarray | None = None  # (112, 112, 3) BGR uint8
    lip_roi: np.ndarray | None = None       # (96, 96) gray uint8
    lip_lm: np.ndarray | None = None        # (40, 2) 정규화된 입술 좌표


@dataclass
class Utterance:
    """발화 1건. .npz 파일 하나에 대응."""

    roi: np.ndarray        # (T, 96, 96) uint8, 25 fps
    lip_lm: np.ndarray     # (T, 40, 2) float32
    valid: np.ndarray      # (T,) bool
    utt_type: str          # "digit" | "fixed" | "challenge"
    label: str             # "3", "3719", "fixed" 등
    speaker_id: str
    fps: float = TARGET_FPS
    meta: dict = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return int(self.roi.shape[0])

    @property
    def valid_ratio(self) -> float:
        return float(self.valid.mean()) if self.valid.size else 0.0

    def is_usable(self, min_ratio: float = 0.8) -> bool:
        return self.num_frames > 0 and self.valid_ratio >= min_ratio


# ---------------------------------------------------------------- ② 얼굴 인식
@dataclass
class FaceScore:
    user_id: str
    similarity: float       # 품질 프레임 평균 코사인 유사도
    min_similarity: float   # 발화 구간 샘플 프레임 중 최솟값
    passed: bool


# ---------------------------------------------------------------- ③ 챌린지
@dataclass
class Challenge:
    challenge_id: str
    digits: list[int]
    text: str               # 화면 표시용 한글, 예: "삼 칠 일"
    slot_sec: float
    created_at: float
    expires_at: float


# ---------------------------------------------------------------- ④ 립리딩
@dataclass
class LipReadResult:
    pred_digits: list[int]
    probs: np.ndarray            # (n_digits, 10)
    challenge_score: float       # 챌린지 숫자 확률의 기하평균
    per_digit_match: list[bool]
    passed: bool


# ---------------------------------------------------------------- ⑤ 입술 개인화
@dataclass
class PersonalScore:
    user_id: str
    distance: float
    score: float                 # 0~1, 높을수록 본인
    passed: bool
    method: str                  # "dtw" | "siamese"


# ---------------------------------------------------------------- ⑥ 점수 융합
@dataclass
class Decision:
    accepted: bool
    reasons: list[str]
    scores: dict
    fused_score: float | None = None
