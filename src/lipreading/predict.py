# ④ 립리딩 추론 진입점 (docs/interface.md 6장)
# 단어 i 는 t0 + i*slot_sec 에 표시되므로, 반응 지연(predict.delay_sec) 뒤 slot_sec 구간의 중앙에서 clip_frames 장을 잘라 분류한다
# 클래스: 챌린지 단어 8개(configs/challenge_vocab.yaml 번호) + 마지막 "그 외". 다른 말을 하면 "그 외" 확률이 올라간다
# 학습 체크포인트가 있으면 모델로 단어 확률을 내고, 없으면 MAR 규칙 판정(mar.py)으로 대신한다
# 음성(audio, 선택): 영상 0초에 맞춘 AudioTrack. 주면 영상+음성 모델은 같은 시각의 음성을 함께 쓰고,
#   MAR 폴백은 단어 구간마다 목소리가 있는지도 본다. 안 주면(마이크 없이 인증할 때) 영상만으로 판정한다
#   통합 인증(src/auth/pipeline.py)은 녹음이 있으면 align_to_video 로 영상 0초에 맞춰 넘긴다 (학습의 shift_to_video 와 같은 방식)
from __future__ import annotations

import dataclasses
from functools import lru_cache
from typing import Callable

import numpy as np

from src.challenge.vocab import load_vocab
from src.challenge.viseme import syllables
from src.common.config import ROOT, load_config, load_thresholds
from src.common.types import Challenge, LipReadResult, Utterance
from src.lipreading.audio import AudioTrack, audio_window, voice_activity
from src.lipreading.inputs import clip_start, extract_clip
from src.lipreading.mar import check_segments, mar_series

WORDS, _ = load_vocab()
NUM_CLASSES = len(WORDS) + 1     # 단어 + "그 외"
OTHER = len(WORDS)               # "그 외" 클래스 번호
# (영상 클립 목록 (T, 96, 96), 같은 시각의 음성 목록 (N,) 14.4 kHz 또는 None) -> (n, NUM_CLASSES) 확률
Classifier = Callable[[list[np.ndarray], "list[np.ndarray] | None"], np.ndarray]


def predict_delay(cfg: dict) -> float:
    # 인증 때 반응 지연: predict.delay_sec, 없으면 학습 클립과 같은 최상위 delay_sec
    return float((cfg.get("predict") or {}).get("delay_sec", cfg.get("delay_sec", 0.4)))


def word_windows(challenge: Challenge, t0: float, delay_sec: float, tail_sec: float) -> list[tuple[float, float]]:
    # 단어별 발화 구간 (시작초, 길이). 마지막 단어는 다음 표시가 없으므로 꼬리를 더 준다
    n = len(challenge.words)
    return [(t0 + i * challenge.slot_sec + delay_sec, challenge.slot_sec + (tail_sec if i == n - 1 else 0.0))
            for i in range(n)]


def _window_utt(utt: Utterance, s: float, d: float) -> Utterance:
    # extract_clip / clip_start 가 prompt 구간 중앙을 기준으로 자르므로, 구간마다 메타만 바꿔 재사용한다
    return dataclasses.replace(utt, meta={**utt.meta, "prompt_onsets_sec": [s], "prompt_durations_sec": [d]})


def word_clips(utt: Utterance, windows: list[tuple[float, float]], n_frames: int) -> list[np.ndarray]:
    return [extract_clip(_window_utt(utt, s, d), n_frames) for s, d in windows]


def word_audio(audio: AudioTrack, utt: Utterance, windows: list[tuple[float, float]],
                n_frames: int) -> list[np.ndarray]:
    # 영상 클립과 같은 시각의 음성 (14.4 kHz)
    return [audio_window(audio, clip_start(_window_utt(utt, s, d), n_frames) / utt.fps, n_frames / utt.fps)
            for s, d in windows]


def challenge_score(probs: np.ndarray, words: list[int]) -> float:
    # 챌린지 단어 확률의 기하평균 (0~1). 한 단어라도 확률이 낮으면 크게 떨어진다
    p = np.clip(probs[np.arange(len(words)), words], 1e-8, 1.0)
    return float(np.exp(np.log(p).mean()))


def result_from_probs(probs: np.ndarray, words: list[int], thr: float, method: str = "model") -> LipReadResult:
    pred = probs.argmax(axis=1).tolist()
    score = challenge_score(probs, words)
    return LipReadResult(pred_words=pred, probs=probs, challenge_score=score,
                         per_word_match=[p == w for p, w in zip(pred, words)], passed=score >= thr,
                         method=method)


def window_spans(windows: list[tuple[float, float]], fps: float) -> list[tuple[int, int]]:
    # (시작초, 길이) -> (시작 프레임, 끝 프레임). 이어지는 구간이 겹치지 않도록 양 끝 모두 내림
    return [(int(np.floor(s * fps + 1e-6)), int(np.floor((s + d) * fps + 1e-6))) for s, d in windows]


def mar_predict(utt: Utterance, words: list[int], windows: list[tuple[float, float]], thr: float,
                cfg: dict | None = None, audio: AudioTrack | None = None) -> LipReadResult:
    # 단어를 맞히지 못하므로: 구간이 통과하면 챌린지 단어에 확률 1, 아니면 균등 분포.
    # 구간마다 그 단어 음절 수에 맞는 입 열림 횟수를 기대한다.
    # challenge_score = 통과한 구간 비율 (모든 구간이 통과해야 1). 음성이 있으면 구간마다 목소리도 있어야 통과
    segs = check_segments(mar_series(utt.lip_lm, utt.valid), window_spans(windows, utt.fps), cfg,
                          [syllables(WORDS[w]) for w in words])
    probs = np.full((len(words), NUM_CLASSES), 1.0 / NUM_CLASSES)
    match = [s.passed for s in segs]
    c = cfg or {}
    if audio is not None and c.get("require_voice", True):
        voiced = voice_activity(audio, windows, c.get("voice_ratio", 4.0))
        match = [m and v for m, v in zip(match, voiced)]
    for i, (ok, word) in enumerate(zip(match, words)):
        if ok:
            probs[i] = 0.0
            probs[i, word] = 1.0
    score = float(np.mean(match)) if match else 0.0
    pred = [w if ok else -1 for w, ok in zip(words, match)]
    return LipReadResult(pred_words=pred, probs=probs, challenge_score=score, per_word_match=match,
                         passed=score >= thr, method="mar")


@lru_cache(maxsize=1)
def _default_classifier(checkpoint: str) -> Classifier | None:
    # 체크포인트가 없거나, 모델 코드(model.load_checkpoint, dataset.make_input)가 아직 없거나,
    # 클래스 수가 지금 단어 목록과 다르면(예전 숫자 모델) None -> 다음 후보 또는 MAR 폴백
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
    if mcfg.get("num_classes") != NUM_CLASSES:
        return None
    return make_classifier(model, mcfg, device)


def make_classifier(model, mcfg: dict, device: str) -> Classifier:
    # 학습된 모델 -> predict 가 쓰는 분류 함수 (재학습 평가 retrain.py 도 같은 경로로 채점한다)
    import torch

    from src.lipreading.audio import to_audio_tensor
    from src.lipreading.dataset import make_input

    model.eval()

    @torch.no_grad()
    def classify(clips: list[np.ndarray], audio_clips: list[np.ndarray] | None = None) -> np.ndarray:
        x = torch.stack([make_input(c, mcfg) for c in clips]).to(device)
        if model.uses_audio and audio_clips is not None:
            a = torch.stack([to_audio_tensor(w) for w in audio_clips]).to(device)
            logits = model(x, a, torch.ones(len(clips), dtype=torch.bool, device=device))
        else:
            logits = model(x)   # 음성 모델이면 음성 자리를 0 으로 채운다 (학습 때 음성 지우기로 대비)
        return torch.softmax(logits, dim=1).cpu().numpy()

    return classify


def checkpoint_candidates(pc: dict) -> list[str]:
    # predict.checkpoints (앞에서부터 있는 것을 사용), 예전 설정 predict.checkpoint 도 받는다
    if pc.get("checkpoints"):
        return list(pc["checkpoints"])
    return [pc.get("checkpoint", "models/lipreading/lipreading_word_olkavs.pt")]


def predict(utt: Utterance, challenge: Challenge, t0: float, classifier: Classifier | None = None,
            audio: AudioTrack | None = None) -> LipReadResult:
    # t0: 첫 단어가 화면에 뜬 시각 (발화 영상 기준 초). classifier 를 주면 그걸로 분류 (테스트/실험용)
    # audio: 영상 0초에 맞춘 음성 (선택)
    cfg = load_config("lipreading")
    pc = cfg.get("predict", {})
    thr = load_thresholds().challenge_thr
    windows = word_windows(challenge, t0, predict_delay(cfg), pc.get("tail_sec", 0.5))
    if classifier is None and pc.get("use_model", True):
        for ckpt in checkpoint_candidates(pc):
            classifier = _default_classifier(ckpt)
            if classifier is not None:
                break
    if classifier is None:
        return mar_predict(utt, challenge.words, windows, thr, cfg.get("mar"), audio)
    # 마지막 단어 클립은 꼬리 포함 구간의 중앙이라 다른 단어보다 tail_sec/2 늦게 잘린다. 일부러 그대로 둔다:
    # 팀 3명 챌린지 30개(화자 제외 평가, 시드 3개)에서 꼬리 없이 자르면 마지막 단어 정확도 67~73% -> 57~63% 로 떨어졌다
    clips = word_clips(utt, windows, cfg["clip_frames"])
    audio_clips = word_audio(audio, utt, windows, cfg["clip_frames"]) if audio is not None else None
    probs = classifier(clips, audio_clips)
    return result_from_probs(np.asarray(probs, dtype=np.float64), challenge.words, thr)
