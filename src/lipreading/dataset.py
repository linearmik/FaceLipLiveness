# ④ 립리딩 학습용 Dataset: digit 발화(.npz) -> 29프레임 클립 -> 프런트엔드 입력 텐서
# 학습은 시간 흔들기 + 96 -> crop_size 랜덤 크롭 + 좌우 반전 + 시간 마스킹, 평가/인증은 중앙 크롭
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from src.common.types import Utterance
from src.data import Record
from src.lipreading.inputs import crop_clip, extract_clip, to_olkavs_tensor


@dataclass
class DigitSample:
    utt: Utterance
    label: int
    speaker_id: str


def is_digit_record(r: Record) -> bool:
    return r.utt_type == "digit" and r.label.isdigit() and len(r.label) == 1


def load_samples(records: list[Record], min_valid: float = 0.8) -> tuple[list[DigitSample], int]:
    # 숫자 단독 발화만 읽고, 얼굴 추적이 부족한 발화는 뺀다. (표본, 제외 수)
    from src.preprocess.io import load_utterance

    out, skipped = [], 0
    for r in records:
        if not is_digit_record(r):
            continue
        utt = load_utterance(r.path)
        if not utt.is_usable(min_valid):
            skipped += 1
            continue
        out.append(DigitSample(utt, int(r.label), r.speaker_id))
    return out, skipped


def make_input(clip: np.ndarray, cfg: dict, rng: np.random.Generator | None = None) -> torch.Tensor:
    # clip (T, 96, 96) uint8 -> (3, T, S, S). rng 가 None 이면 평가용(증강 없음)
    clip = crop_clip(clip, cfg["crop_size"], rng)
    if rng is not None:
        aug = cfg.get("augment", {})
        if rng.random() < aug.get("hflip", 0.0):
            clip = clip[:, :, ::-1]
        m = int(rng.integers(0, aug.get("time_mask", 0) + 1))
        if m:
            clip = clip.copy()
            s = int(rng.integers(0, clip.shape[0] - m + 1))
            clip[s:s + m] = clip.mean(axis=0).astype(clip.dtype)
    return to_olkavs_tensor(np.ascontiguousarray(clip), cfg["input_size"])


class DigitClipDataset(Dataset):
    def __init__(self, samples: list[DigitSample], train: bool, cfg: dict, seed: int = 0):
        self.samples, self.train, self.cfg = samples, train, cfg
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        s = self.samples[i]
        # 인증(predict)과 같게 표시 구간 중앙에서 반응 지연만큼 뒤를 중심으로 자른다
        delay = int(round(self.cfg.get("delay_sec", 0.0) * s.utt.fps))
        if self.train:
            j = self.cfg.get("augment", {}).get("time_jitter", 0)
            clip = extract_clip(s.utt, self.cfg["clip_frames"], delay + int(self.rng.integers(-j, j + 1)))
            return make_input(clip, self.cfg, self.rng), s.label
        return make_input(extract_clip(s.utt, self.cfg["clip_frames"], delay), self.cfg), s.label
