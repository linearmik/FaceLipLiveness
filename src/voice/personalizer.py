# 목소리 개인화: 등록 소리들의 화자 임베딩과 코사인 유사도 (말한 내용과 상관없이 비교)
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.common.types import PersonalScore
from src.voice.audio import SR


class VoicePersonalizer:
    method = "voice"

    def __init__(self, embedder, threshold: float = 0.5, template: str = "mean"):
        if template not in ("mean", "nearest"):
            raise ValueError(f"template 은 mean, nearest 중 하나: {template}")
        self.embed, self.threshold, self.template = embedder, threshold, template
        self.clips: dict[str, np.ndarray] = {}
        self.n_base: dict[str, int] = {}

    def _emb(self, audios: list[np.ndarray]) -> np.ndarray:
        return np.stack([self.embed(a, SR) for a in audios])

    def enroll(self, user_id: str, audios: list[np.ndarray]) -> None:
        if not audios:
            raise ValueError("등록할 소리가 없습니다.")
        self.clips[user_id] = self._emb(audios)
        self.n_base[user_id] = len(audios)

    def add_templates(self, user_id: str, audios: list[np.ndarray], max_templates: int = 40) -> None:
        # 템플릿 갱신: 처음 등록분은 남기고, 추가분은 오래된 것부터 교체
        e, base = self.clips[user_id], self.n_base.get(user_id, len(self.clips[user_id]))
        e = np.concatenate([e, self._emb(audios)])
        keep = max(max_templates, base)
        if len(e) > keep:
            e = np.concatenate([e[:base], e[len(e) - (keep - base):]]) if keep > base else e[:base]
        self.clips[user_id] = e

    def _vecs(self, user_id: str) -> np.ndarray:
        e = self.clips[user_id]
        if self.template == "nearest":
            return e
        c = e.mean(0)
        return (c / max(float(np.linalg.norm(c)), 1e-9))[None]

    def score(self, user_id: str, audio: np.ndarray) -> PersonalScore:
        if user_id not in self.clips:
            raise KeyError(f"등록되지 않은 사용자: {user_id}")
        cos = float((self._vecs(user_id) @ self.embed(audio, SR)).max())
        s = (cos + 1.0) / 2.0
        return PersonalScore(user_id=user_id, distance=1.0 - cos, score=s, passed=s >= self.threshold,
                             method=self.method)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        users = sorted(self.clips)
        np.savez_compressed(path, users=np.array([u for u in users for _ in self.clips[u]]),
                            vecs=np.concatenate([self.clips[u] for u in users]) if users else np.zeros((0, 1)),
                            n_base=json.dumps(self.n_base), template=self.template)

    def load_templates(self, path: str | Path) -> None:
        with np.load(path, allow_pickle=False) as z:
            grouped: dict[str, list] = {}
            for u, v in zip(z["users"], z["vecs"]):
                grouped.setdefault(str(u), []).append(v)
            base = json.loads(str(z["n_base"]))
        self.clips.update({u: np.stack(v) for u, v in grouped.items()})
        self.n_base.update({u: base.get(u, len(v)) for u, v in grouped.items()})
