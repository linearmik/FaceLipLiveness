# ④ 립리딩 추론 진입점 (docs/interface.md 6장)
# 숫자 i 는 t0 + i*slot_sec 에 표시되므로, 반응 지연(delay_sec) 뒤 slot_sec 구간의 중앙에서 29프레임을 잘라 분류한다
# 학습 체크포인트가 있으면 모델로 숫자 확률을 내고, 없으면 MAR 규칙 판정(mar.py)으로 대신한다
from __future__ import annotations

import dataclasses
from functools import lru_cache
from typing import Callable

import numpy as np

from src.common.config import ROOT, load_config, load_thresholds
from src.common.types import Challenge, LipReadResult, Utterance
from src.lipreading.inputs import extract_clip
from src.lipreading.mar import check_segments, mar_series

NUM_CLASSES = 10
Classifier = Callable[[list[np.ndarray]], np.ndarray]   # 클립 목록 (T, 96, 96) -> (n, 10) 확률


def digit_windows(challenge: Challenge, t0: float, delay_sec: float, tail_sec: float) -> list[tuple[float, float]]:
    # 숫자별 발화 구간 (시작초, 길이). 마지막 숫자는 다음 표시가 없으므로 꼬리를 더 준다
    n = len(challenge.digits)
    return [(t0 + i * challenge.slot_sec + delay_sec, challenge.slot_sec + (tail_sec if i == n - 1 else 0.0))
            for i in range(n)]


def digit_clips(utt: Utterance, windows: list[tuple[float, float]], n_frames: int) -> list[np.ndarray]:
    # extract_clip 이 prompt 구간 중앙을 기준으로 자르므로, 구간마다 메타만 바꿔 재사용한다
    return [extract_clip(dataclasses.replace(utt, meta={**utt.meta, "prompt_onsets_sec": [s],
                                                        "prompt_durations_sec": [d]}), n_frames)
            for s, d in windows]


def challenge_score(probs: np.ndarray, digits: list[int]) -> float:
    # 챌린지 숫자 확률의 기하평균 (0~1). 한 숫자라도 확률이 낮으면 크게 떨어진다
    p = np.clip(probs[np.arange(len(digits)), digits], 1e-8, 1.0)
    return float(np.exp(np.log(p).mean()))


def result_from_probs(probs: np.ndarray, digits: list[int], thr: float, method: str = "model") -> LipReadResult:
    pred = probs.argmax(axis=1).tolist()
    score = challenge_score(probs, digits)
    return LipReadResult(pred_digits=pred, probs=probs, challenge_score=score,
                         per_digit_match=[p == d for p, d in zip(pred, digits)], passed=score >= thr,
                         method=method)


def window_spans(windows: list[tuple[float, float]], fps: float) -> list[tuple[int, int]]:
    # (시작초, 길이) -> (시작 프레임, 끝 프레임). 이어지는 구간이 겹치지 않도록 양 끝 모두 내림
    return [(int(np.floor(s * fps + 1e-6)), int(np.floor((s + d) * fps + 1e-6))) for s, d in windows]


def mar_predict(utt: Utterance, digits: list[int], windows: list[tuple[float, float]], thr: float,
                cfg: dict | None = None) -> LipReadResult:
    # 숫자를 맞히지 못하므로: 구간이 통과하면 챌린지 숫자에 확률 1, 아니면 균등 분포.
    # challenge_score = 통과한 구간 비율 (모든 구간이 통과해야 1)
    segs = check_segments(mar_series(utt.lip_lm, utt.valid), window_spans(windows, utt.fps), cfg)
    probs = np.full((len(digits), NUM_CLASSES), 1.0 / NUM_CLASSES)
    match = [s.passed for s in segs]
    for i, (ok, digit) in enumerate(zip(match, digits)):
        if ok:
            probs[i] = 0.0
            probs[i, digit] = 1.0
    score = float(np.mean(match)) if match else 0.0
    pred = [d if ok else -1 for d, ok in zip(digits, match)]
    return LipReadResult(pred_digits=pred, probs=probs, challenge_score=score, per_digit_match=match,
                         passed=score >= thr, method="mar")


@lru_cache(maxsize=1)
def _default_classifier(checkpoint: str) -> Classifier | None:
    # 체크포인트가 없거나 모델 코드(model.load_checkpoint, dataset.make_input)가 아직 없으면 None -> MAR 폴백
    path = ROOT / checkpoint
    if not path.exists():
        return None
    try:
        import torch

        from src.lipreading.dataset import make_input
        from src.lipreading.model import load_checkpoint, resolve_device
    except ImportError:
        return None
    device = resolve_device("auto")
    model, mcfg = load_checkpoint(path, device)

    @torch.no_grad()
    def classify(clips: list[np.ndarray]) -> np.ndarray:
        x = torch.stack([make_input(c, mcfg) for c in clips]).to(device)
        return torch.softmax(model(x), dim=1).cpu().numpy()

    return classify


def predict(utt: Utterance, challenge: Challenge, t0: float, classifier: Classifier | None = None) -> LipReadResult:
    # t0: 첫 숫자가 화면에 뜬 시각 (발화 영상 기준 초). classifier 를 주면 그걸로 분류 (테스트/실험용)
    cfg = load_config("lipreading")
    pc = cfg.get("predict", {})
    thr = load_thresholds().challenge_thr
    windows = digit_windows(challenge, t0, cfg.get("delay_sec", 0.4), pc.get("tail_sec", 0.5))
    if classifier is None and pc.get("use_model", True):
        classifier = _default_classifier(pc.get("checkpoint", "models/lipreading/lipreading_olkavs.pt"))
    if classifier is None:
        return mar_predict(utt, challenge.digits, windows, thr, cfg.get("mar"))
    probs = classifier(digit_clips(utt, windows, cfg["clip_frames"]))
    return result_from_probs(np.asarray(probs, dtype=np.float64), challenge.digits, thr)
