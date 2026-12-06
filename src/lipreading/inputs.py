# ④ 우리 Utterance(흑백 96x96 입술 ROI) -> OLKAVS 프런트엔드 입력 텐서 변환
# 프런트엔드가 기대하는 형태: (3, T, S, S) float, 흑백을 3채널로 복제하고 클립 전체를 평균/표준편차로 표준화
from __future__ import annotations

import cv2
import numpy as np
import torch

from src.common.types import Utterance

CLIP_FRAMES = 35  # n_frames 를 주지 않을 때의 기본값. 학습/인증은 configs/lipreading.yaml 의 clip_frames 를 넘긴다


def extract_clip(utt: Utterance, n_frames: int = CLIP_FRAMES, shift: int = 0) -> np.ndarray:
    # 첫 프롬프트 구간(prompt_onsets_sec, prompt_durations_sec)의 중앙을 기준으로 n_frames 장을 자른다
    # 메타가 없으면 발화 중앙. shift 만큼 중심을 옮긴다(학습 증강). 범위를 벗어나는 프레임은 양 끝 프레임으로 채운다
    return utt.roi[clip_indices(utt, n_frames, shift)]


def clip_indices(utt: Utterance, n_frames: int = CLIP_FRAMES, shift: int = 0) -> np.ndarray:
    # extract_clip 이 고르는 프레임 번호 (그림에서 원본 시각/랜드마크를 맞출 때 사용)
    start = clip_start(utt, n_frames, shift)
    return np.clip(np.arange(start, start + n_frames), 0, utt.num_frames - 1)


def clip_start(utt: Utterance, n_frames: int = CLIP_FRAMES, shift: int = 0) -> int:
    # 클립 첫 프레임 번호 (영상 범위 밖이면 음수/초과 그대로). 음성 구간을 같은 시각으로 자를 때 사용
    onsets = utt.meta.get("prompt_onsets_sec")
    durs = utt.meta.get("prompt_durations_sec")
    if onsets and durs:
        center = (onsets[0] + durs[0] / 2) * utt.fps
    else:
        center = utt.num_frames / 2
    return int(round(center + shift - n_frames / 2))


def _indices_around(center: float, n_frames: int, total: int) -> np.ndarray:
    start = int(round(center - n_frames / 2))
    return np.clip(np.arange(start, start + n_frames), 0, total - 1)


def clip_around(roi: np.ndarray, center: float, n_frames: int = CLIP_FRAMES) -> np.ndarray:
    # center(프레임 단위) 를 중심으로 n_frames 장, 범위 밖은 양 끝 프레임으로 채운다
    return roi[_indices_around(center, n_frames, roi.shape[0])]


def crop_clip(clip: np.ndarray, crop: int, rng: np.random.Generator | None = None) -> np.ndarray:
    # rng 가 있으면 랜덤 크롭(학습), 없으면 중앙 크롭(평가/인증). clip: (T, H, W)
    h, w = clip.shape[1:3]
    if crop >= min(h, w):
        return clip
    if rng is None:
        y, x = (h - crop) // 2, (w - crop) // 2
    else:
        y, x = int(rng.integers(0, h - crop + 1)), int(rng.integers(0, w - crop + 1))
    return clip[:, y:y + crop, x:x + crop]


def to_olkavs_tensor(clip: np.ndarray, size: int = 96) -> torch.Tensor:
    # clip: (T, H, W) uint8 흑백 -> (3, T, size, size) float32
    frames = clip.astype(np.float32)
    if size != frames.shape[-1]:
        frames = np.stack([cv2.resize(f, (size, size), interpolation=cv2.INTER_LINEAR) for f in frames])
    x = torch.from_numpy(frames)[None].repeat(3, 1, 1, 1)
    return (x - x.mean()) / (x.std() + 1e-6)
