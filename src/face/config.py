"""얼굴 모듈 전용 설정 읽기. common/은 건드리지 않는다."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


@lru_cache(maxsize=1)
def load_config() -> dict:
    # 임계값(thresholds.yaml) + 얼굴 모델 설정과 경로(face.yaml)를 합쳐서 돌려준다
    cfg: dict = {}
    for name in ("thresholds.yaml", "face.yaml"):
        with open(CONFIG_DIR / name, encoding="utf-8") as f:
            cfg.update(yaml.safe_load(f) or {})
    return cfg