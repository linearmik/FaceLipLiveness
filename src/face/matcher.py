"""등록, 1:1 검증, 1:N 식별."""
from __future__ import annotations

import numpy as np

from src.face.config import load_config, PROJECT_ROOT
from src.common.types import FaceScore
from src.face.model import embed
from src.face.store import load_db, save_db


def _normalize(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


def enroll(user_id: str, aligned_faces: list[np.ndarray]) -> None:
    feats = embed(aligned_faces)
    if len(feats) == 0:
        raise ValueError("등록할 얼굴이 없습니다.")
    template = _normalize(feats.mean(axis=0)).astype(np.float32)
    db = load_db()
    db[user_id] = template
    save_db(db)


def verify(user_id: str, aligned_faces: list[np.ndarray]) -> FaceScore:
    cfg = load_config()
    db = load_db()
    if user_id not in db:
        raise KeyError(f"등록되지 않은 사용자: {user_id}")
    feats = embed(aligned_faces)
    if len(feats) == 0:
        return FaceScore(user_id=user_id, similarity=-1.0,
                         min_similarity=-1.0, passed=False)
    sims = feats @ db[user_id]
    similarity = float(sims.mean())
    min_sim = float(sims.min())
    passed = similarity >= cfg["face_thr"] and min_sim >= cfg["face_min_thr"]
    return FaceScore(user_id=user_id, similarity=similarity,
                     min_similarity=min_sim, passed=bool(passed))


def identify(aligned_faces: list[np.ndarray], top_k: int = 5) -> list[tuple[str, float]]:
    db = load_db()
    if not db or not aligned_faces:
        return []
    feats = embed(aligned_faces)
    query = _normalize(feats.mean(axis=0))
    scores = [(uid, float(query @ t)) for uid, t in db.items()]
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]