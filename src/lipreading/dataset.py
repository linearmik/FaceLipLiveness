# ④ 립리딩 학습용 Dataset: digit 발화(.npz) -> 29프레임 클립 -> 프런트엔드 입력 텐서
# 학습은 시간 흔들기 + 96 -> crop_size 랜덤 크롭 + 좌우 반전 + 시간 마스킹, 평가/인증은 중앙 크롭
# 음성: 녹화 영상과 같은 이름의 .wav (data/raw/<화자>/<세션>/<이름>.wav) 가 있으면 같은 시각 구간을 함께 자른다
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.common.config import DATA_DIR
from src.common.types import Utterance
from src.data import Record
from src.lipreading.audio import SAMPLE_RATE, AudioTrack, audio_window, load_wav, resample, to_audio_tensor
from src.lipreading.inputs import clip_start, crop_clip, extract_clip, to_olkavs_tensor

RAW_DIR = DATA_DIR / "raw"


@dataclass
class DigitSample:
    utt: Utterance
    label: int
    speaker_id: str
    audio: AudioTrack | None = None     # 14.4 kHz, 0초 = 영상 0초. 없으면 음성 없이 학습


def audio_path_for(r: Record, raw_root: str | Path = RAW_DIR) -> Path:
    # 전처리된 발화(npz) -> 원본 녹화 옆의 음성 파일
    return Path(raw_root) / r.speaker_id / r.session / f"{r.path.stem}.wav"


def is_digit_record(r: Record) -> bool:
    return r.utt_type == "digit" and r.label.isdigit() and len(r.label) == 1


def load_samples(records: list[Record], min_valid: float = 0.8, raw_root: str | Path | None = RAW_DIR,
                 ) -> tuple[list[DigitSample], int]:
    # 숫자 단독 발화만 읽고, 얼굴 추적이 부족한 발화는 뺀다. (표본, 제외 수). raw_root=None 이면 음성을 읽지 않음
    from src.preprocess.io import load_utterance

    out, skipped = [], 0
    for r in records:
        if not is_digit_record(r):
            continue
        utt = load_utterance(r.path)
        if not utt.is_usable(min_valid):
            skipped += 1
            continue
        audio = None
        if raw_root is not None and audio_path_for(r, raw_root).exists():
            audio = resample(load_wav(audio_path_for(r, raw_root)), SAMPLE_RATE)
        out.append(DigitSample(utt, int(r.label), r.speaker_id, audio))
    return out, skipped


def make_audio_input(track: AudioTrack | None, start_frame: int, n_frames: int, fps: float) -> tuple[torch.Tensor, bool]:
    # 영상 클립과 같은 시각 [start/fps, (start+n)/fps) 의 음성 -> ((1, N) 텐서, 음성 있음 여부)
    n = int(round(n_frames / fps * SAMPLE_RATE))
    if track is None:
        return torch.zeros(1, n), False
    return to_audio_tensor(audio_window(track, start_frame / fps, n_frames / fps)), True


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

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, bool, int]:
        # (영상 (3, T, S, S), 음성 (1, N), 음성 있음, 숫자). 음성이 없으면 0 텐서와 False
        s = self.samples[i]
        n = self.cfg["clip_frames"]
        # 인증(predict)과 같게 표시 구간 중앙에서 반응 지연만큼 뒤를 중심으로 자른다
        shift = int(round(self.cfg.get("delay_sec", 0.0) * s.utt.fps))
        if self.train:
            j = self.cfg.get("augment", {}).get("time_jitter", 0)
            shift += int(self.rng.integers(-j, j + 1))
        x = make_input(extract_clip(s.utt, n, shift), self.cfg, self.rng if self.train else None)
        a, has_a = make_audio_input(s.audio, clip_start(s.utt, n, shift), n, s.utt.fps)
        return x, a, has_a, s.label
