# ④ 립리딩 평가: 숫자 정확도, 혼동행렬(configs/challenge_vocab.yaml의 confusing_pairs 갱신 근거)
from __future__ import annotations

import numpy as np


def confusion_matrix(y_true, y_pred, num_classes: int = 10) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def accuracy(y_true, y_pred) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred))) if len(y_true) else 0.0


def confusing_pairs(cm: np.ndarray, min_rate: float = 0.15) -> list[list[int]]:
    # 쌍 (i, j) 의 혼동률 = (i->j + j->i) / (i 샘플 수 + j 샘플 수). min_rate 이상이면 후보, 혼동률 큰 순
    cm = np.asarray(cm)
    support = cm.sum(axis=1)
    pairs = []
    for i in range(len(cm)):
        for j in range(i + 1, len(cm)):
            n = support[i] + support[j]
            if n and (cm[i, j] + cm[j, i]) / n >= min_rate:
                pairs.append(((cm[i, j] + cm[j, i]) / n, [i, j]))
    return [p for _, p in sorted(pairs, key=lambda t: -t[0])]
