# 설정 파일(configs/*.yaml) 로딩, 임계값은 코드에 쓰지 않고 여기서만 읽는다
from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"


def load_config(name_or_path: str | Path) -> dict:
    # "face" -> configs/face.yaml, 경로를 주면 그 파일을 읽는다
    p = Path(name_or_path)
    if p.suffix != ".yaml":
        p = CONFIG_DIR / f"{name_or_path}.yaml"
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


@dataclass
class Thresholds:
    face_thr: float = 0.40
    face_min_thr: float = 0.30
    challenge_thr: float = 0.50
    personal_thr: float = 0.50
    sync_thr: float = 0.30
    fusion_weights: dict = field(default_factory=lambda: {"face": 0.5, "challenge": 0.3, "personal": 0.2})
    valid_ratio_min: float = 0.8


def load_thresholds(path: str | Path = CONFIG_DIR / "thresholds.yaml") -> Thresholds:
    return Thresholds(**load_config(path))


def set_seed(seed: int) -> None:
    # 재현성: torch 가 설치되어 있으면 torch seed 도 함께 고정한다
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
