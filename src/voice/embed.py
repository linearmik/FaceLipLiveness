# 화자 임베딩: SpeechBrain ECAPA-TDNN (VoxCeleb 학습, 192차원), 처음 쓸 때 models/ecapa 에 내려받음
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from src.voice.audio import SR

ROOT = Path(__file__).resolve().parents[2]
MIN_SAMPLES = SR // 2


@lru_cache(maxsize=2)
def _model(source: str, savedir: str, device: str):
    try:
        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError:
        from speechbrain.pretrained import EncoderClassifier
    kw = {}
    try:  # 기본값(심볼릭 링크)은 Windows 에서 관리자 권한이나 개발자 모드가 없으면 실패 (WinError 1314)
        from speechbrain.utils.fetching import LocalStrategy
        kw["local_strategy"] = LocalStrategy.COPY
    except ImportError:
        pass
    return EncoderClassifier.from_hparams(source=source, savedir=savedir, run_opts={"device": device}, **kw)


class EcapaEmbedder:
    def __init__(self, source: str = "speechbrain/spkrec-ecapa-voxceleb", savedir: str | Path = ROOT / "models/ecapa",
                 device: str = "cpu"):
        self.source, self.savedir, self.device = source, str(savedir), device

    def __call__(self, audio: np.ndarray, sr: int = SR) -> np.ndarray:
        import torch
        if sr != SR:
            raise ValueError(f"{SR}Hz 소리만 지원합니다 (받은 값 {sr}).")
        if len(audio) < MIN_SAMPLES:
            audio = np.pad(audio, (0, MIN_SAMPLES - len(audio)))
        with torch.no_grad():
            e = _model(self.source, self.savedir, self.device).encode_batch(torch.from_numpy(audio.astype(np.float32))[None])
        e = e.squeeze().cpu().numpy().astype(np.float32)
        return e / max(float(np.linalg.norm(e)), 1e-9)
