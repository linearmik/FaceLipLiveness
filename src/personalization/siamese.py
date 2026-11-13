# 입술 개인화 v2: 입술 좌표 시퀀스 -> 화자 임베딩 (같은 숫자를 말한 같은 사람끼리 가깝게 학습)
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.types import PersonalScore, Utterance
from src.personalization.dtw import features as dtw_features


def seq_features(utt: Utterance) -> np.ndarray:
    # 좌표 (T, 80) + 프레임 간 변화량 (T, 80)
    x = dtw_features(utt).astype(np.float32)
    d = np.diff(x, axis=0, prepend=x[:1])
    return np.concatenate([x, d], axis=1)


class LipEncoder(nn.Module):
    def __init__(self, in_dim: int = 160, hidden: int = 128, emb: int = 64):
        super().__init__()
        dims = [in_dim, hidden, hidden, hidden]
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv1d(i, o, 3, padding=1), nn.BatchNorm1d(o), nn.ReLU())
            for i, o in zip(dims[:-1], dims[1:])
        )
        self.proj = nn.Linear(hidden * 2, emb)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).float()
        h = x * m
        for block in self.blocks:
            h = block(h.transpose(1, 2)).transpose(1, 2) * m  # 패딩 프레임이 실제 프레임에 섞이지 않게
        n = m.sum(1).clamp(min=1.0)
        mean = (h * m).sum(1) / n
        std = (((h - mean.unsqueeze(1)) ** 2 * m).sum(1) / n).clamp(min=1e-6).sqrt()  # 시간축 평균, 표준편차 풀링
        return F.normalize(self.proj(torch.cat([mean, std], dim=-1)), dim=-1)


def collate(seqs: list[np.ndarray], mu: np.ndarray, sd: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    T = max(len(s) for s in seqs)
    x = np.zeros((len(seqs), T, seqs[0].shape[1]), np.float32)
    mask = np.zeros((len(seqs), T), bool)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = (s - mu) / sd
        mask[i, :len(s)] = True
    return torch.from_numpy(x), torch.from_numpy(mask)


def save_checkpoint(path: str | Path, model: LipEncoder, mu: np.ndarray, sd: np.ndarray,
                    cfg: dict, split: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "mu": mu, "sd": sd, "cfg": cfg, "split": split}, path)


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[LipEncoder, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = LipEncoder(**ckpt["cfg"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


class SiamesePersonalizer:
    method = "siamese"

    def __init__(self, model_path: str | Path, threshold: float = 0.5, device: str = "cpu"):
        self.model_path = str(model_path)
        self.model, ckpt = load_checkpoint(model_path, device)
        self.mu, self.sd = ckpt["mu"], ckpt["sd"]
        self.split = ckpt.get("split", {})
        self.threshold = threshold
        self.device = device
        self.templates: dict[str, np.ndarray] = {}

    @torch.no_grad()
    def embed(self, utts: list[Utterance]) -> np.ndarray:
        x, mask = collate([seq_features(u) for u in utts], self.mu, self.sd)
        return self.model(x.to(self.device), mask.to(self.device)).cpu().numpy()

    def enroll(self, user_id: str, utts: list[Utterance]) -> None:
        c = self.embed(utts).mean(0)
        self.templates[user_id] = c / max(np.linalg.norm(c), 1e-9)

    def save(self, path: str | Path) -> None:
        # 등록 템플릿(사용자별 임베딩)만 저장, 가중치는 model_path 의 체크포인트를 그대로 씀
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        users = sorted(self.templates)
        vecs = np.stack([self.templates[u] for u in users]) if users else np.zeros((0, 1), np.float32)
        np.savez_compressed(path, users=np.array(users), vecs=vecs, model_path=self.model_path)

    def load_templates(self, path: str | Path) -> None:
        with np.load(path, allow_pickle=False) as z:
            self.templates.update({str(u): v for u, v in zip(z["users"], z["vecs"])})

    def score(self, user_id: str, utt: Utterance) -> PersonalScore:
        if user_id not in self.templates:
            raise KeyError(f"등록되지 않은 사용자: {user_id}")
        cos = float(self.embed([utt])[0] @ self.templates[user_id])
        s = (cos + 1.0) / 2.0  # 코사인 유사도 [-1, 1] -> [0, 1]
        return PersonalScore(user_id=user_id, distance=1.0 - cos, score=s,
                             passed=s >= self.threshold, method=self.method)
