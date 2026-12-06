# ④ 립리딩 음성 입력: OLKAVS 오디오 프런트엔드(1D ResNet) + 음성 파일/구간 처리
# 가중치는 IIP-Sogang/olkavs-avspeech 의 audio_visual.pt 중 `encoder.audio_model.front.*` 만 사용한다
# 입력: 14.4 kHz 모노 원본 파형 (클립마다 평균 0, 표준편차 1) -> 출력: 30 fps, 프레임마다 512차원
#
# 음성은 공용 자료형(Utterance)에 넣지 않고 립리딩 안에서만 다룬다. 약속:
#   - 녹화 영상 <stem>.mp4 옆의 <stem>.wav, 16bit PCM. 0번 샘플과 영상 첫 프레임의 차이는 .json 의 audio_offset_sec
#   - 코드 안에서는 AudioTrack(samples, sr) 로 들고 다니며, 0초 = 영상 0초
from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

AUDIO_PREFIX = "encoder.audio_model.front."
SAMPLE_RATE = 14400          # OLKAVS 오디오 모델 입력 (OLKAVS 저장소 configs/inference.yaml 의 audio_sample_rate)
FRAMES_PER_SEC = 30          # 14400 / 480 (conv1 stride 3 x 2 x 2 x 2 x avg_pool 20)


@dataclass
class AudioTrack:
    samples: np.ndarray       # (N,) float32, 모노
    sr: int

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sr


# ---------------------------------------------------------------- 파일 / 리샘플링

def load_wav(path: str | Path) -> AudioTrack:
    # 16bit PCM wav -> float32 모노 (-1~1). 표준 라이브러리 wave 만 사용
    with wave.open(str(path), "rb") as w:
        sr, ch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if width != 2:
        raise ValueError(f"16bit PCM wav 만 지원합니다: {path} (sampwidth={width})")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return AudioTrack(x, sr)


def shift_to_video(track: AudioTrack, offset_sec: float) -> AudioTrack:
    # 녹화 도구는 소리 시작 - 영상 첫 프레임 시각을 audio_offset_sec 로 남긴다 (양수: 소리가 늦게 시작)
    # -> 0번 샘플이 영상 첫 프레임이 되도록 앞을 0 으로 채우거나 잘라낸다
    n = int(round(abs(offset_sec) * track.sr))
    if n == 0:
        return track
    x = track.samples
    x = np.concatenate([np.zeros(n, np.float32), x]) if offset_sec > 0 else x[n:]
    return AudioTrack(x.astype(np.float32), track.sr)


def save_wav(path: str | Path, track: AudioTrack) -> None:
    pcm = (np.clip(track.samples, -1, 1) * 32767).astype("<i2")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(track.sr))
        w.writeframes(pcm.tobytes())


def resample(track: AudioTrack, sr: int = SAMPLE_RATE) -> AudioTrack:
    # FFT 리샘플링 (주파수 영역에서 자르거나 0을 채움 = 이상적 저역통과). 수 초 길이 클립용
    if track.sr == sr or len(track.samples) == 0:
        return AudioTrack(track.samples.astype(np.float32), sr)
    n_out = int(round(len(track.samples) * sr / track.sr))
    spec = torch.fft.rfft(torch.from_numpy(track.samples.astype(np.float64)))
    keep = n_out // 2 + 1
    out = torch.zeros(keep, dtype=spec.dtype)
    m = min(keep, spec.shape[0])
    out[:m] = spec[:m]
    y = torch.fft.irfft(out, n=n_out) * (n_out / len(track.samples))
    return AudioTrack(y.numpy().astype(np.float32), sr)


def audio_window(track: AudioTrack, start_sec: float, dur_sec: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    # [start, start + dur) 구간, sr 로 맞춘 뒤 범위 밖은 0 으로 채운다 -> (round(dur*sr),)
    if track.sr != sr:
        track = resample(track, sr)
    n = int(round(dur_sec * sr))
    a = int(round(start_sec * sr))
    out = np.zeros(n, dtype=np.float32)
    lo, hi = max(a, 0), min(a + n, len(track.samples))
    if hi > lo:
        out[lo - a:hi - a] = track.samples[lo:hi]
    return out


def to_audio_tensor(wave_clip: np.ndarray) -> torch.Tensor:
    # (N,) -> (1, N), 클립마다 평균 0 / 표준편차 1 (OLKAVS audio_normalize). 무음이면 0
    x = torch.from_numpy(np.asarray(wave_clip, dtype=np.float32))[None]
    sd = x.std()
    return (x - x.mean()) / sd if sd > 1e-6 else torch.zeros_like(x)


def voice_activity(track: AudioTrack, spans_sec: list[tuple[float, float]], ratio: float = 4.0,
                   frame_sec: float = 0.02) -> list[bool]:
    # 구간마다 목소리가 있는지: 구간 안 최대 프레임 에너지가 녹음 전체의 배경 소음(하위 20%) 의 ratio 배 이상
    f = max(1, int(frame_sec * track.sr))
    n = len(track.samples) // f
    if n == 0:
        return [False] * len(spans_sec)
    rms = np.sqrt((track.samples[: n * f].reshape(n, f) ** 2).mean(axis=1) + 1e-12)
    floor = max(float(np.percentile(rms, 20)), 1e-4)
    out = []
    for s, d in spans_sec:
        a, b = max(0, int(s / frame_sec)), min(n, int(np.ceil((s + d) / frame_sec)))
        out.append(bool(b > a and rms[a:b].max() >= ratio * floor))
    return out


# ---------------------------------------------------------------- 오디오 프런트엔드 (원본 Resnet1D_front 와 같은 구조)

class ResidualCell1d(nn.Module):
    # conv-bn-relu-conv-bn-relu 잔차 가지 + 지름길, 합친 뒤 ReLU 없음 (시각 프런트엔드 ResidualCell2d 와 같은 규칙)
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, identity: bool = True):
        super().__init__()
        pad = (kernel_size - 1) // 2
        stride = 1 if identity else 2
        self.shortcut = nn.Identity() if identity else nn.Conv1d(in_ch, out_ch, 1, stride=2)
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(),
            nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x) + self.shortcut(x)


def _stage(in_ch: int, out_ch: int, downsample: bool) -> nn.Sequential:
    return nn.Sequential(ResidualCell1d(in_ch, out_ch, identity=not downsample), ResidualCell1d(out_ch, out_ch))


class AudioFrontend(nn.Module):
    # (B, 1, N) 14.4 kHz 파형 -> (B, L, 512), L ≈ N / 480 (30 fps)
    def __init__(self, out_dim: int = 512):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv1d(1, 64, kernel_size=79, stride=3, padding=39), nn.BatchNorm1d(64), nn.ReLU())
        self.conv2 = _stage(64, 64, downsample=False)
        self.conv3 = _stage(64, 128, downsample=True)
        self.conv4 = _stage(128, 256, downsample=True)
        self.conv5 = _stage(256, out_dim, downsample=True)
        self.avg_pool = nn.AvgPool1d(21, 20, padding=10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv5(self.conv4(self.conv3(self.conv2(self.conv1(x)))))
        return self.avg_pool(x).transpose(1, 2)


def load_olkavs_audio_frontend(path: str | Path, device: str = "cpu") -> AudioFrontend:
    # weights_only=True: 출처가 외부인 .pt 를 일반 pickle 로 열지 않는다
    ckpt = torch.load(path, map_location=device, weights_only=True)
    state = {k[len(AUDIO_PREFIX):]: v for k, v in ckpt.items() if k.startswith(AUDIO_PREFIX)}
    model = AudioFrontend().to(device)
    model.load_state_dict(state, strict=True)  # 키/shape 가 하나라도 다르면 여기서 실패
    return model.eval()
