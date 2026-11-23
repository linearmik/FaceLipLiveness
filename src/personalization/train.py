# 샴 인코더 학습 (train_siamese.py, cv_personalization.py 공용)
from __future__ import annotations

import random
import time

import numpy as np
import torch

from src.personalization.siamese import LipEncoder, collate, seq_features


def geo_augment(coords: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    # 날마다 달라지는 입 모양 흉내: 입 벌림 크기, 입 폭, 약간의 기울기 (T, 80) -> (T, 80)
    pts = coords.reshape(len(coords), -1, 2)
    base = pts.mean(0)
    move = (pts - base) * [rng.uniform(0.85, 1.15), rng.uniform(0.75, 1.25)]
    base = base * [rng.uniform(0.95, 1.05), rng.uniform(0.95, 1.05)]
    a = rng.uniform(-0.08, 0.08)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return ((base + move) @ rot.T).reshape(len(coords), -1)


def augment(x: np.ndarray, rng: np.random.Generator, sd: np.ndarray, geo: bool = False) -> np.ndarray:
    if geo:
        c = geo_augment(x[:, :x.shape[1] // 2], rng)
        x = np.concatenate([c, np.diff(c, axis=0, prepend=c[:1])], axis=1)
    T = len(x)
    if T > 6:
        a, b = rng.integers(0, 3), rng.integers(0, 3)
        x = x[a:T - b]
    f = rng.uniform(0.8, 1.25)  # 말하는 속도 변화
    n = max(3, int(round(len(x) * f)))
    src = np.linspace(0, len(x) - 1, n)
    x = np.stack([np.interp(src, np.arange(len(x)), x[:, j]) for j in range(x.shape[1])], axis=1)
    return (x + rng.normal(0, 0.05, x.shape) * sd).astype(np.float32)


def batch_hard_triplet(emb: torch.Tensor, labels: torch.Tensor, margin: float) -> torch.Tensor:
    dist = 1.0 - emb @ emb.T
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    pos = dist.masked_fill(~same | eye, -1.0).max(1).values
    neg = dist.masked_fill(same, 9.0).min(1).values
    return torch.relu(pos - neg + margin).mean()


def train_encoder(data: dict, train_speakers: list[str], steps: int = 3000, speakers_per_batch: int = 8,
                  utts_per_speaker: int = 4, lr: float = 1e-3, margin: float = 0.3, hidden: int = 128,
                  emb: int = 64, device: str = "cpu", seed: int = 0, log=print, geo_aug: bool = False
                  ) -> tuple[LipEncoder, np.ndarray, np.ndarray, dict]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    feats = {s: {d: [seq_features(u) for u in us] for d, us in data[s].items()} for s in train_speakers}
    frames = np.concatenate([f for s in feats.values() for fs in s.values() for f in fs])
    mu, sd = frames.mean(0), frames.std(0) + 1e-6

    P, K = speakers_per_batch, utts_per_speaker
    usable = {d: [s for s in feats if len(feats[s].get(d, [])) >= K] for d in range(10)}
    digits = [d for d, ss in usable.items() if len(ss) >= P]
    if not digits:
        raise ValueError("배치를 만들 수 있는 숫자가 없습니다. utts_per_speaker 나 speakers_per_batch 를 줄이세요.")

    cfg = {"in_dim": frames.shape[1], "hidden": hidden, "emb": emb}
    model = LipEncoder(**cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    tic, running = time.time(), 0.0
    for step in range(1, steps + 1):
        d = rng.choice(digits)
        spks = rng.choice(usable[d], P, replace=False)
        seqs, labels = [], []
        for i, s in enumerate(spks):
            for j in rng.choice(len(feats[s][d]), K, replace=False):
                seqs.append(augment(feats[s][d][j], rng, sd, geo_aug))
                labels.append(i)
        x, mask = collate(seqs, mu, sd)
        model.train()
        out = model(x.to(device), mask.to(device))
        loss = batch_hard_triplet(out, torch.tensor(labels, device=device), margin)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        running += loss.item()
        if log and step % 200 == 0:
            log(f"step {step:5d}  loss {running / 200:.4f}  {time.time() - tic:.0f}s")
            running = 0.0
    return model.cpu().eval(), mu, sd, cfg
