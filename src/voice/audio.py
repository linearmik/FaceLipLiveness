# 마이크 녹음, wav, 영상 시간축 맞추기 (16kHz 모노)
from __future__ import annotations

import atexit
import json
import threading
import time
import wave
from collections import deque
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
    # offset = 소리 시작 시각 - 영상 첫 프레임 시각
    a = max(0, int(round((start_sec - offset_sec) * sr)))
    b = len(audio) if end_sec is None else max(a, int(round((end_sec - offset_sec) * sr)))
    return audio[a:b]


def clip_audio(npz_or_video: str | Path, meta: dict | None = None) -> tuple[np.ndarray, int, float] | None:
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
    # 배경 소음(하위 20%) 기준으로 말한 구간만 남김 (최대 소리 기준만 쓰면 카페 소음도 말로 잡힘)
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
    n = int(round(abs(offset_sec) * sr))
    if offset_sec >= 0:
        return np.concatenate([np.zeros(n, np.float32), audio.astype(np.float32)])
    return audio[n:].astype(np.float32)


class MicRecorder:
    # 마이크는 처음 한 번만 열고 계속 켜 둔 채 start~stop 구간만 잘라 줌 (맥에서 영상마다 열고 닫으면 가끔 멈춤)
    # start_time 은 영상과 같은 time.perf_counter 기준
    def __init__(self, sr: int = SR, device=None, keep_sec: float = 120.0):
        self.sr, self.device, self.keep_sec = sr, device, keep_sec
        self.blocks: deque[tuple[float, np.ndarray]] = deque()
        self.lock = threading.Lock()
        self.start_time: float | None = None
        self._mark: float | None = None
        self._stream = None

    def _cb(self, indata, frames, t, status):
        t_first = time.perf_counter() - frames / self.sr
        with self.lock:
            self.blocks.append((t_first, indata[:, 0].copy()))
            while self.blocks and t_first - self.blocks[0][0] > self.keep_sec:
                self.blocks.popleft()

    def _open(self) -> None:
        import sounddevice as sd
        self._stream = sd.InputStream(samplerate=self.sr, channels=1, dtype="float32", callback=self._cb,
                                      device=self.device)
        self._stream.start()
        atexit.register(self.close)
        time.sleep(0.3)  # 처음 열 때 마이크가 소리를 보내기 시작할 때까지

    def start(self) -> None:
        if self._stream is None:
            self._open()
        self.start_time, self._mark = None, time.perf_counter()

    def stop(self) -> np.ndarray:
        if self._mark is None:
            return np.zeros(0, np.float32)
        time.sleep(2 * 1024 / self.sr)  # 마지막 블록이 들어올 때까지
        with self.lock:
            sel = [(t, b) for t, b in self.blocks if t + len(b) / self.sr > self._mark]
        self._mark = None
        if not sel:
            return np.zeros(0, np.float32)
        self.start_time = sel[0][0]
        return np.concatenate([b for _, b in sel])

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
