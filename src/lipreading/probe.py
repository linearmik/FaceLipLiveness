# ④ 프런트엔드 특징이 단어(+ 그 외) 구분에 쓸 만한지 보는 선형 프로브
# 클립마다 시간 평균한 512차원 특징을 만들고, 학습에 쓰지 않은 그룹(화자)을 맞히는 정확도로 평가한다
from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def clip_embedding(model, x: torch.Tensor) -> np.ndarray:
    # x: (3, T, S, S) -> (512,) 시간 평균
    return model(x[None]).mean(dim=1)[0].cpu().numpy()


def leave_one_group_out(groups: np.ndarray):
    for g in sorted(set(groups.tolist())):
        test = np.where(groups == g)[0]
        train = np.where(groups != g)[0]
        yield train, test


def _standardize(xtr: np.ndarray, xte: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    return (xtr - mu) / sd, (xte - mu) / sd


def centroid_predict(xtr, ytr, xte, num_classes: int | None = None) -> np.ndarray:
    # 클래스별 평균 벡터와의 코사인 유사도가 가장 큰 클래스
    xtr, xte = _standardize(xtr, xte)
    n = num_classes or int(ytr.max()) + 1
    cents = np.full((n, xtr.shape[1]), np.nan)
    for c in range(n):
        if (ytr == c).any():
            cents[c] = xtr[ytr == c].mean(0)
    unit = lambda a: a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9)
    sim = unit(xte) @ unit(np.nan_to_num(cents, nan=0.0)).T
    sim[:, np.isnan(cents).any(1)] = -np.inf  # 학습에 없던 클래스는 후보에서 제외
    return sim.argmax(1)


def linear_predict(xtr, ytr, xte, steps: int = 300, weight_decay: float = 1e-2, seed: int = 0,
                   num_classes: int | None = None) -> np.ndarray:
    # 소프트맥스 회귀 (전체 배치 Adam), 규모가 작아서 CPU 로 충분하다
    xtr, xte = _standardize(xtr, xte)
    torch.manual_seed(seed)
    xt, yt = torch.tensor(xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.long)
    lin = torch.nn.Linear(xt.shape[1], num_classes or int(ytr.max()) + 1)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=weight_decay)
    for _ in range(steps):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(lin(xt), yt).backward()
        opt.step()
    with torch.no_grad():
        return lin(torch.tensor(xte, dtype=torch.float32)).argmax(1).numpy()


def evaluate(x: np.ndarray, y: np.ndarray, groups: np.ndarray, num_classes: int | None = None) -> dict:
    # 그룹 하나를 통째로 빼서 테스트하는 교차검증, 결과는 전체 예측을 모아서 계산
    n = num_classes or int(y.max()) + 1
    pred = {"centroid": np.full(len(y), -1), "linear": np.full(len(y), -1)}
    for train, test in leave_one_group_out(groups):
        pred["centroid"][test] = centroid_predict(x[train], y[train], x[test], n)
        pred["linear"][test] = linear_predict(x[train], y[train], x[test], num_classes=n)
    out = {"n": int(len(y)), "n_groups": int(len(set(groups.tolist()))), "chance": 1 / n}
    for name, p in pred.items():
        out[f"{name}_acc"] = float((p == y).mean())
        out[f"{name}_per_class"] = {int(c): float((p[y == c] == c).mean()) for c in range(n) if (y == c).any()}
        cm = np.zeros((n, n), dtype=int)
        for t, q in zip(y, p):
            cm[t, q] += 1
        out[f"{name}_confusion"] = cm.tolist()
    return out
