# ④ 립리딩 웹캠 테스트용 마이크 녹음: 영상 프레임 시각(time.perf_counter)과 같은 시계로 음성을 잘라 준다
# 마이크를 계속 열어 두고 블록마다 "첫 샘플의 perf_counter 시각"을 기록 -> 원하는 시각 구간만 꺼낸다
# sounddevice 는 mediapipe 설치 시 함께 설치된다 (없으면 MicRecorder 생성 시 ImportError)
from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np

from src.lipreading.audio import AudioTrack


class AudioBuffer:
    # (블록 첫 샘플 시각, 블록) 목록에서 [t_start, t_end) 구간을 0초 = t_start 인 AudioTrack 으로 만든다
    def __init__(self, sr: int, keep_sec: float = 120.0):
        self.sr, self.keep_sec = sr, keep_sec
        self.blocks: deque[tuple[float, np.ndarray]] = deque()
        self.lock = threading.Lock()

    def add(self, t_first: float, block: np.ndarray) -> None:
        with self.lock:
            self.blocks.append((t_first, np.asarray(block, dtype=np.float32).reshape(-1)))
            while self.blocks and self.blocks[-1][0] - self.blocks[0][0] > self.keep_sec:
                self.blocks.popleft()

    def track_between(self, t_start: float, t_end: float) -> AudioTrack:
        n = max(0, int(round((t_end - t_start) * self.sr)))
        out = np.zeros(n, dtype=np.float32)
        with self.lock:
            blocks = list(self.blocks)
        for t0, b in blocks:
            a = int(round((t0 - t_start) * self.sr))      # 이 블록이 out 에서 시작하는 위치
            lo, hi = max(a, 0), min(a + len(b), n)
            if hi > lo:
                out[lo:hi] = b[lo - a:hi - a]
        return AudioTrack(out, self.sr)


class MicRecorder:
    # with MicRecorder() as mic: ... mic.buffer.track_between(t0, t1)
    def __init__(self, sr: int = 16000, device=None, block: int = 512):
        import sounddevice as sd

        self.sr = sr
        self.buffer = AudioBuffer(sr)
        self._stream = sd.InputStream(samplerate=sr, channels=1, dtype="float32", blocksize=block,
                                      device=device, callback=self._callback)
        self._offset: float | None = None   # perf_counter - stream.time
        self._t_start: float | None = None  # 첫 샘플의 perf_counter 시각
        self._count = 0                     # 지금까지 받은 샘플 수

    def _callback(self, indata, frames, time_info, status) -> None:
        # 블록마다 장치가 알려 주는 시각은 수 ms 씩 흔들리므로, 첫 블록 시각만 쓰고 이후는 샘플 수로 이어 붙인다
        if self._t_start is None:
            adc = getattr(time_info, "inputBufferAdcTime", 0.0)
            if self._offset is not None and adc > 0:
                self._t_start = adc + self._offset                       # 장치 시계 -> perf_counter
            else:
                self._t_start = time.perf_counter() - frames / self.sr   # 시각 정보가 없는 장치
        self.buffer.add(self._t_start + self._count / self.sr, indata[:, 0].copy())
        self._count += frames

    def __enter__(self) -> "MicRecorder":
        self._stream.start()
        self._offset = time.perf_counter() - self._stream.time
        return self

    def __exit__(self, *exc) -> None:
        self._stream.stop()
        self._stream.close()
