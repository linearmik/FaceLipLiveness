# SyncNet 입-소리 동기 (Chung & Zisserman 2016). 구조는 joonson/syncnet_python (MIT), 가중치는 VGG 배포 (연구용, CC BY)
from __future__ import annotations

import shutil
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
    # syncnet_python 과 같은 자르기 (학습 때와 같아야 함)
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
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


MIRROR_REPO = "saracen9/syncnet-v2"  # Hugging Face 의 원본 그대로 사본 (VGG 사이트가 자주 끊김)
EXPECTED_MB = (50, 56)               # 파라미터 1,363만 개 x 4바이트 = 약 52MB


def _fetch(url: str, tmp: Path) -> None:
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)


def _from_mirror(tmp: Path) -> None:
    from huggingface_hub import hf_hub_download, list_repo_files
    name = next(f for f in list_repo_files(MIRROR_REPO) if f.endswith((".model", ".pt", ".pth")))
    shutil.copy(hf_hub_download(MIRROR_REPO, filename=name), tmp)


def download_weights(path: str | Path = DEFAULT_WEIGHTS) -> Path:
    # VGG 원본 -> 실패하면 Hugging Face 사본. .part 로 받고 크기 확인 후 이름 변경 (깨진 파일이 남지 않게)
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    errors = []
    for name, get in (("VGG", lambda: _fetch(WEIGHTS_URL, tmp)), ("Hugging Face 사본", lambda: _from_mirror(tmp))):
        print(f"SyncNet 가중치 내려받는 중: {name}")
        try:
            get()
            mb = tmp.stat().st_size / 1e6
            if EXPECTED_MB[0] <= mb <= EXPECTED_MB[1]:
                tmp.replace(path)
                return path
            errors.append(f"{name}: 크기 {mb:.1f}MB")
        except Exception as e:  # noqa: BLE001
            errors.append(f"{name}: {e}")
        tmp.unlink(missing_ok=True)
    raise IOError("SyncNet 가중치를 받지 못했습니다 (" + "; ".join(errors) + "). 다른 컴퓨터의 models/syncnet_v2.model 을 복사해도 됩니다.")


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
    # 맥 GPU(mps)가 지원하지 않는 연산이면 CPU 로 다시 계산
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
    # 학습 때처럼 int16 크기 소리로 계산 (13, 100fps)
    import python_speech_features
    return np.asarray(python_speech_features.mfcc(audio.astype(np.float64) * 32768.0, sr)).T


def crops_array(frames) -> np.ndarray:
    out, last = [], np.full((CROP_SIZE, CROP_SIZE, 3), 110, np.uint8)
    for r in frames:
        if getattr(r, "sync_crop", None) is not None:
            last = r.sync_crop
        out.append(last)
    return np.stack(out) if out else np.zeros((0, CROP_SIZE, CROP_SIZE, 3), np.uint8)


def lip_feats(crops: np.ndarray, model=None, batch: int = 20):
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
    # 영상 1프레임 = MFCC 4칸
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


def conf_from_feats(lip, aud, start_frame: int = 0, vshift: int = 15, active=None) -> tuple[float, int]:
    # 확신도 = 어긋남별 평균 거리의 중앙값 - 최솟값 (클수록 입과 소리가 맞음)
    import torch
    T = min(len(lip), len(aud))
    if T - start_frame < 5:
        return 0.0, 0
    lip, aud = lip[start_frame:T], aud[start_frame:T]
    audp = torch.nn.functional.pad(aud, (0, 0, vshift, vshift))
    rows = range(len(lip))
    if active is not None:
        sel = [i for i in rows if start_frame + i < len(active) and active[start_frame + i]]
        rows = sel if len(sel) >= 5 else rows
    win = 2 * vshift + 1
    d = torch.stack([torch.nn.functional.pairwise_distance(lip[[i]].repeat(win, 1), audp[i:i + win])
                     for i in rows])
    md = d.mean(0)
    mn, idx = torch.min(md, 0)
    return float(torch.median(md) - mn), int(vshift - idx)


def sync_offset_conf(crops: np.ndarray, audio: np.ndarray, sr: int, offset_sec: float, start_frame: int = 0,
                     vshift: int = 15, model=None) -> tuple[float, int]:
    model = model or load_model()
    return conf_from_feats(lip_feats(crops, model), aud_feats(audio, sr, offset_sec, len(crops), model),
                           start_frame, vshift)
