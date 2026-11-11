"""사용자별 얼굴 임베딩 저장소 (원본 이미지는 저장하지 않음)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.face.config import load_config, PROJECT_ROOT


def _db_path() -> Path:
    p = PROJECT_ROOT / load_config()["paths"]["face_db"]
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def load_db() -> dict[str, np.ndarray]:
    path = _db_path()
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k].astype(np.float32) for k in data.files}


def save_db(db: dict[str, np.ndarray]) -> None:
    np.savez(_db_path(), **db)


def get_template(user_id: str) -> np.ndarray | None:
    return load_db().get(user_id)