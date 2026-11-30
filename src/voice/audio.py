# 마이크 녹음, wav 읽기/쓰기, 영상 시간축에 맞춰 자르기 (16kHz 모노)
from __future__ import annotations

import json
import time
import wave
from pathlib import Path

import numpy as np

SR = 16000


def write_wav(path: str | Path, audio: np.ndarray, sr: int = SR) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"16bit PCM wav 만 지원합니다: {path}")
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768.0
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels()).mean(1)
        return x, w.getframerate()


def crop(audio: np.ndarray, sr: int, offset_sec: float, start_sec: float, end_sec: float | None = None) -> np.ndarray:
    # 영상 첫 프레임 기준 시각 [start, end) 의 소리. offset = 소리 시작 시각 - 영상 첫 프레임 시각
    a = max(0, int(round((start_sec - offset_sec) * sr)))
    b = len(audio) if end_sec is None else max(a, int(round((end_sec - offset_sec) * sr)))
    return audio[a:b]


def clip_audio(npz_or_video: str | Path, meta: dict | None = None) -> tuple[np.ndarray, int, float] | None:
    # 전처리 폴더의 .wav 를 먼저 찾고, 없으면 원본 영상 옆 .wav (없으면 None)
    p = Path(npz_or_video)
    cands = [p.with_suffix(".wav")]
    if meta and meta.get("source"):
        cands.append(Path(meta["source"]).with_suffix(".wav"))
    for c in cands:
        if c.exists():
            x, sr = read_wav(c)
            side = c.with_suffix(".json")
            off = (meta or {}).get("audio_offset_sec")
            if off is None and side.exists():
                off = json.loads(side.read_text(encoding="utf-8")).get("audio_offset_sec")
            return x, sr, float(off or 0.0)
    return None


def trim_silence(audio: np.ndarray, sr: int = SR, floor_db: float = 12.0, rel_db: float = -30.0,
                 margin_sec: float = 0.1, frame_sec: float = 0.02) -> np.ndarray:
    # 말한 구간만 이어 붙임: 배경 소음(하위 20%)보다 floor_db 이상 크고, 가장 큰 소리에서 rel_db 안쪽인 프레임 (앞뒤 margin 여유)
    n = max(1, int(frame_sec * sr))
    k = len(audio) // n
    if k == 0:
        return audio
    e = 10 * np.log10(np.mean(audio[:k * n].reshape(k, n) ** 2, axis=1) + 1e-10)
    on = e > max(float(np.percentile(e, 20)) + floor_db, float(e.max()) + rel_db)
    if not on.any():
        return audio
    m = int(round(margin_sec / frame_sec))
    keep = np.convolve(on.astype(float), np.ones(2 * m + 1), "same") > 0
    return audio[:k * n].reshape(k, n)[keep].reshape(-1)


def align_to_video(audio: np.ndarray, sr: int, offset_sec: float) -> np.ndarray:
    # 영상 첫 프레임 = 0초가 되게 맞춘 소리 (소리가 늦게 시작했으면 앞을 0으로 채움)
    n = int(round(abs(offset_sec) * sr))
    if offset_sec >= 0:
        return np.concatenate([np.zeros(n, np.float32), audio.astype(np.float32)])
    return audio[n:].astype(np.float32)


class MicRecorder:
    # 녹화와 동시에 마이크 녹음, start_time 은 time.perf_counter 기준 (영상 시각과 맞추는 데 씀)
    def __init__(self, sr: int = SR, device=None):
        self.sr, self.device = sr, device
        self.chunks: list[np.ndarray] = []
        self.start_time: float | None = None
        self._stream = None

    def _cb(self, indata, frames, t, status):
        if self.start_time is None:
            self.start_time = time.perf_counter() - frames / self.sr
        self.chunks.append(indata[:, 0].copy())

    def start(self) -> None:
        import sounddevice as sd
        self.chunks, self.start_time = [], None
        self._stream = sd.InputStream(samplerate=self.sr, channels=1, dtype="float32", callback=self._cb,
                                      device=self.device)
        self._stream.start()

    def stop(self) -> np.ndarray:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        return np.concatenate(self.chunks) if self.chunks else np.zeros(0, np.float32)
