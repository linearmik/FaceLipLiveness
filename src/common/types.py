# 모듈 간 공통 자료형, 바꿀 때는 docs/interface.md 도 함께 수정
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

TARGET_FPS = 25.0
UTT_TYPES = ("word", "digit", "fixed", "challenge")   # digit: 예전 숫자 녹화, GRID 숫자 구간


@dataclass
class FrameResult:
    face_found: bool
    timestamp: float
    bbox: np.ndarray | None = None
    landmarks: np.ndarray | None = None     # (478, 2) 픽셀 좌표
    kps5: np.ndarray | None = None          # 왼눈, 오른눈, 코, 왼입꼬리, 오른입꼬리 (이미지 기준)
    yaw: float | None = None
    sharpness: float | None = None
    aligned_face: np.ndarray | None = None  # (112, 112, 3) BGR
    lip_roi: np.ndarray | None = None       # (96, 96) gray
    lip_lm: np.ndarray | None = None        # (40, 2) 정규화 좌표
    sync_crop: np.ndarray | None = None     # (224, 224, 3) BGR 얼굴, SyncNet 입-소리 동기 검사용 (요청할 때만)


@dataclass
class Utterance:
    roi: np.ndarray        # (T, 96, 96) uint8
    lip_lm: np.ndarray     # (T, 40, 2) float32
    valid: np.ndarray      # (T,) bool
    utt_type: str
    label: str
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


@dataclass
class FaceScore:
    user_id: str
    similarity: float
    min_similarity: float
    passed: bool


@dataclass
class Challenge:
    challenge_id: str
    words: list[int]             # 단어 번호 (configs/challenge_vocab.yaml words)
    text: str
    slot_sec: float
    created_at: float
    expires_at: float


@dataclass
class LipReadResult:
    pred_words: list[int]        # 구간별 예측 단어 번호, 단어 수(8) = "그 외", MAR 폴백 탈락 구간은 -1
    probs: np.ndarray            # (n_words, 단어 수 + 1)
    challenge_score: float
    per_word_match: list[bool]
    passed: bool
    method: str = "model"        # model: 학습 모델 | mar: 입 벌림 비율 규칙 폴백


@dataclass
class PersonalScore:
    user_id: str
    distance: float
    score: float
    passed: bool
    method: str


@dataclass
class Decision:
    accepted: bool
    reasons: list[str]
    scores: dict
    fused_score: float | None = None
