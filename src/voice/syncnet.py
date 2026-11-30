# 입-소리 동기 검사 (SyncNet, Chung & Zisserman 2016): 얼굴 영상 5프레임과 같은 0.2초 소리(MFCC)가 맞는지 학습된 모델로 판단
# 코드 구조와 평가 방식은 joonson/syncnet_python (MIT), 가중치 syncnet_v2.model 은 VGG 배포본 (연구용, CC BY)
from __future__ import annotations

import urllib.request
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from src.voice.audio import align_to_video

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_URL = "http://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model"
DEFAULT_WEIGHTS = ROOT / "models/syncnet_v2.model"
CROP_SIZE = 224


def face_crop(frame_bgr: np.ndarray, bbox: np.ndarray, cs: float = 0.4) -> np.ndarray:
    # syncnet_python 과 같은 자르기: 얼굴 상자 크기 기준으로 아래쪽을 더 넉넉하게, 224x224
    x1, y1, x2, y2 = bbox
    bs = max(x2 - x1, y2 - y1) / 2
    my, mx = (y1 + y2) / 2, (x1 + x2) / 2
    bsi = int(bs * (1 + 2 * cs))
    pad = cv2.copyMakeBorder(frame_bgr, bsi, bsi, bsi, bsi, cv2.BORDER_CONSTANT, value=(110, 110, 110))
    my, mx = my + bsi, mx + bsi
    face = pad[int(my - bs):int(my + bs * (1 + 2 * cs)), int(mx - bs * (1 + cs)):int(mx + bs * (1 + cs))]
    return cv2.resize(face, (CROP_SIZE, CROP_SIZE))


def _build():
    import torch.nn as nn

    class S(nn.Module):
        def __init__(self, n: int = 1024):
            super().__init__()
            self.netcnnaud = nn.Sequential(
                nn.Conv2d(1, 64, (3, 3), (1, 1), (1, 1)), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                nn.MaxPool2d((1, 1), (1, 1)),
                nn.Conv2d(64, 192, (3, 3), (1, 1), (1, 1)), nn.BatchNorm2d(192), nn.ReLU(inplace=True),
                nn.MaxPool2d((3, 3), (1, 2)),
                nn.Conv2d(192, 384, (3, 3), padding=(1, 1)), nn.BatchNorm2d(384), nn.ReLU(inplace=True),
                nn.Conv2d(384, 256, (3, 3), padding=(1, 1)), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, (3, 3), padding=(1, 1)), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
                nn.MaxPool2d((3, 3), (2, 2)),
                nn.Conv2d(256, 512, (5, 4), padding=(0, 0)), nn.BatchNorm2d(512), nn.ReLU())
            self.netfcaud = nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, n))
            self.netfclip = nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, n))
            self.netcnnlip = nn.Sequential(
                nn.Conv3d(3, 96, (5, 7, 7), (1, 2, 2), 0), nn.BatchNorm3d(96), nn.ReLU(inplace=True),
                nn.MaxPool3d((1, 3, 3), (1, 2, 2)),
                nn.Conv3d(96, 256, (1, 5, 5), (1, 2, 2), (0, 1, 1)), nn.BatchNorm3d(256), nn.ReLU(inplace=True),
                nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)),
                nn.Conv3d(256, 256, (1, 3, 3), padding=(0, 1, 1)), nn.BatchNorm3d(256), nn.ReLU(inplace=True),
                nn.Conv3d(256, 256, (1, 3, 3), padding=(0, 1, 1)), nn.BatchNorm3d(256), nn.ReLU(inplace=True),
                nn.Conv3d(256, 256, (1, 3, 3), padding=(0, 1, 1)), nn.BatchNorm3d(256), nn.ReLU(inplace=True),
                nn.MaxPool3d((1, 3, 3), (1, 2, 2)),
                nn.Conv3d(256, 512, (1, 6, 6), padding=0), nn.BatchNorm3d(512), nn.ReLU(inplace=True))

        def forward_aud(self, x):
            return self.netfcaud(self.netcnnaud(x).flatten(1))

        def forward_lip(self, x):
            return self.netfclip(self.netcnnlip(x).flatten(1))

    return S()


def best_device() -> str:
    # NVIDIA GPU(실습실 서버) > 맥 GPU(Apple Silicon) > CPU
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def download_weights(path: str | Path = DEFAULT_WEIGHTS) -> Path:
    # 임시 파일로 끝까지 받은 뒤 크기를 확인하고 이름을 바꿈 (중간에 끊기면 깨진 파일이 남지 않게)
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    print(f"SyncNet 가중치 내려받는 중: {WEIGHTS_URL}")
    with urllib.request.urlopen(WEIGHTS_URL) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        while chunk := r.read(1 << 20):
            f.write(chunk)
    if total and tmp.stat().st_size != total:
        tmp.unlink(missing_ok=True)
        raise IOError(f"SyncNet 가중치를 끝까지 받지 못했습니다 ({tmp.stat().st_size if tmp.exists() else 0}/{total} bytes). 다시 실행하세요.")
    tmp.replace(path)
    return path


@lru_cache(maxsize=2)
def load_model(path: str = str(DEFAULT_WEIGHTS), device: str | None = None):
    import torch
    device = device or best_device()
    model = _build()
    try:
        state = torch.load(download_weights(path), map_location="cpu", weights_only=False)
    except (RuntimeError, EOFError) as e:
        raise RuntimeError(f"SyncNet 가중치 파일이 깨졌습니다. {path} 를 지우고 다시 실행하세요. ({e})") from e
    own = model.state_dict()
    for k, v in state.items():
        own[k].copy_(v)
    return model.to(device).eval()


def _run(fn, x):
    # GPU 에서 계산하고 결과는 CPU 로. 맥 GPU 가 지원하지 않는 연산이면 모델을 CPU 로 옮겨 다시 계산
    model = fn.__self__
    dev = next(model.parameters()).device
    try:
        return fn(x.to(dev)).cpu()
    except (RuntimeError, NotImplementedError):
        if dev.type == "cpu":
            raise
        print(f"[warn] {dev.type} 에서 SyncNet 계산 실패, CPU 로 계산합니다.")
        model.to("cpu")
        return getattr(model, fn.__name__)(x)


def mfcc(audio: np.ndarray, sr: int) -> np.ndarray:
    # (13, 100fps) syncnet_python 과 같은 MFCC (int16 크기의 소리 기준)
    import python_speech_features
    return np.asarray(python_speech_features.mfcc(audio.astype(np.float64) * 32768.0, sr)).T


def crops_array(frames) -> np.ndarray:
    # FrameResult 목록 -> (T, 224, 224, 3). 얼굴을 못 찾은 프레임은 직전 얼굴(없으면 회색)로 채움
    out, last = [], np.full((CROP_SIZE, CROP_SIZE, 3), 110, np.uint8)
    for r in frames:
        if getattr(r, "sync_crop", None) is not None:
            last = r.sync_crop
        out.append(last)
    return np.stack(out) if out else np.zeros((0, CROP_SIZE, CROP_SIZE, 3), np.uint8)


def lip_feats(crops: np.ndarray, model=None, batch: int = 20):
    # (T, 224, 224, 3) -> (T-4, 1024): 프레임 i 부터 5프레임씩
    import torch
    model = model or load_model()
    im = torch.from_numpy(np.ascontiguousarray(crops.transpose(3, 0, 1, 2))).float()[None]
    out = []
    with torch.no_grad():
        for i in range(0, len(crops) - 4, batch):
            idx = range(i, min(len(crops) - 4, i + batch))
            out.append(_run(model.forward_lip, torch.cat([im[:, :, v:v + 5] for v in idx])))
    return torch.cat(out) if out else torch.zeros(0, 1024)


def aud_feats(audio: np.ndarray, sr: int, offset_sec: float, n_frames: int, model=None, batch: int = 20):
    # 영상 프레임 i 에 맞는 0.2초 소리 -> (n, 1024). 소리는 영상 0초에 맞춘 뒤 MFCC (영상 1프레임 = MFCC 4칸)
    import torch
    model = model or load_model()
    cc = mfcc(align_to_video(audio, sr, offset_sec), sr)
    n = min(n_frames, cc.shape[1] // 4 - 4)
    au = torch.from_numpy(cc).float()[None, None]
    out = []
    with torch.no_grad():
        for i in range(0, max(0, n), batch):
            idx = range(i, min(n, i + batch))
            out.append(_run(model.forward_aud, torch.cat([au[:, :, :, v * 4:v * 4 + 20] for v in idx])))
    return torch.cat(out) if out else torch.zeros(0, 1024)


def conf_from_feats(lip, aud, start_frame: int = 0, vshift: int = 15) -> tuple[float, int]:
    # 반환: (확신도, 어긋남 프레임). 확신도 = 어긋남별 평균 거리의 중앙값 - 최솟값 (클수록 입과 소리가 맞음)
    import torch
    T = min(len(lip), len(aud))
    if T - start_frame < 5:
        return 0.0, 0
    lip, aud = lip[start_frame:T], aud[start_frame:T]
    audp = torch.nn.functional.pad(aud, (0, 0, vshift, vshift))
    win = 2 * vshift + 1
    d = torch.stack([torch.nn.functional.pairwise_distance(lip[[i]].repeat(win, 1), audp[i:i + win])
                     for i in range(len(lip))])
    md = d.mean(0)
    mn, idx = torch.min(md, 0)
    return float(torch.median(md) - mn), int(vshift - idx)


def sync_offset_conf(crops: np.ndarray, audio: np.ndarray, sr: int, offset_sec: float, start_frame: int = 0,
                     vshift: int = 15, model=None) -> tuple[float, int]:
    model = model or load_model()
    return conf_from_feats(lip_feats(crops, model), aud_feats(audio, sr, offset_sec, len(crops), model),
                           start_frame, vshift)
