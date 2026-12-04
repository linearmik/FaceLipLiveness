import numpy as np

from src.common.types import Challenge, Utterance
from src.lipreading.mar import CORNER_L, CORNER_R, LOWER_INNER, UPPER_INNER, check_segment, count_peaks, mar_series
from src.lipreading.predict import (challenge_score, word_clips, word_windows, mar_predict, predict,
                                    result_from_probs)

FPS = 25.0


def lip_lm_from_mar(mar: np.ndarray) -> np.ndarray:
    # 가로 폭 1, 세로 벌림 = mar 인 입술 랜드마크
    lm = np.zeros((len(mar), 40, 2), np.float32)
    lm[:, CORNER_L, 0], lm[:, CORNER_R, 0] = -0.5, 0.5
    lm[:, UPPER_INNER, 1], lm[:, LOWER_INNER, 1] = -mar / 2, mar / 2
    return lm


def speaking_mar(n_words: int, t0: float, slot: float, delay: float, total: float) -> np.ndarray:
    # 각 단어 구간 가운데에서 입을 한 번 열었다 닫는다
    t = np.arange(int(total * FPS)) / FPS
    mar = np.full(len(t), 0.05)
    for i in range(n_words):
        c = t0 + i * slot + delay + slot / 2
        mar += 0.4 * np.exp(-((t - c) / 0.12) ** 2)
    return mar


def make_utt(mar: np.ndarray) -> Utterance:
    n = len(mar)
    roi = (np.arange(n) % 256).astype(np.uint8)[:, None, None] * np.ones((1, 96, 96), np.uint8)
    return Utterance(roi=roi, lip_lm=lip_lm_from_mar(mar), valid=np.ones(n, bool), utt_type="challenge",
                     label="372", speaker_id="S001", fps=FPS)


def challenge(words=(3, 7, 1)) -> Challenge:
    return Challenge("c1", list(words), "지하철 피아노 무지개", 1.0, 0.0, 15.0)


def test_mar_series_ratio_and_interpolation():
    mar = np.array([0.1, 0.2, 0.3, 0.4])
    valid = np.array([True, False, True, True])
    out = mar_series(lip_lm_from_mar(mar), valid)
    assert np.allclose(out, [0.1, 0.2, 0.3, 0.4])


def test_count_peaks_ignores_small_wiggles():
    x = np.array([0, 0.5, 0, 0.02, 0, 0.5, 0])
    assert count_peaks(x, 0.05) == 2


def test_check_segment_static_vs_one_syllable():
    static = np.full(25, 0.1)
    one = 0.05 + 0.4 * np.exp(-((np.arange(25) - 12) / 3) ** 2)
    assert not check_segment(static).passed
    s = check_segment(one)
    assert s.passed and s.peaks == 1


def test_word_windows_last_has_tail():
    w = word_windows(challenge(), t0=1.0, delay_sec=0.4, tail_sec=0.5)
    assert w == [(1.4, 1.0), (2.4, 1.0), (3.4, 1.5)]


def test_predict_delay_prefers_predict_section():
    # 인증 때 지연은 predict.delay_sec, 없으면 학습 클립과 같은 최상위 delay_sec
    from src.lipreading.predict import predict_delay

    assert predict_delay({"delay_sec": -0.05, "predict": {"delay_sec": 0.2}}) == 0.2
    assert predict_delay({"delay_sec": -0.05, "predict": {}}) == -0.05
    assert predict_delay({"delay_sec": -0.05}) == -0.05


def test_word_clips_center_on_window():
    utt = make_utt(np.zeros(150))
    clips = word_clips(utt, [(1.0, 1.0)], 29)          # 중앙 1.5초 = 37.5 프레임
    assert clips[0].shape == (29, 96, 96)
    assert abs(int(clips[0][14, 0, 0]) - 37.5) <= 1


def test_challenge_score_is_geometric_mean():
    probs = np.full((2, 9), 0.0)
    probs[0, 3], probs[1, 7] = 0.81, 0.25
    assert abs(challenge_score(probs, [3, 7]) - 0.45) < 1e-6


def test_result_from_probs_fields():
    probs = np.eye(9)[[3, 2, 1]] * 0.9 + 0.01
    r = result_from_probs(probs, [3, 7, 1], thr=0.5)
    assert r.pred_words == [3, 2, 1] and r.per_word_match == [True, False, True]
    assert r.method == "model" and not r.passed


def test_mar_predict_passes_speaking_and_rejects_photo():
    ch, t0 = challenge(), 1.0
    w = word_windows(ch, t0, 0.4, 0.5)
    live = mar_predict(make_utt(speaking_mar(3, t0, 1.0, 0.4, 6.0)), ch.words, w, thr=0.5)
    assert live.passed and live.challenge_score == 1.0 and live.method == "mar"
    assert live.pred_words == [3, 7, 1]
    photo = mar_predict(make_utt(np.full(150, 0.05)), ch.words, w, thr=0.5)
    assert not photo.passed and photo.challenge_score == 0.0 and photo.pred_words == [-1, -1, -1]


def test_mar_predict_counts_opening_near_window_edge():
    # 반응이 늦어 입이 가장 크게 벌어진 순간이 구간 끝 근처여도 그 구간의 열림으로 센다
    # (구간 안에서만 봉우리를 찾으면 계속 올라가기만 하는 모양이라 0회가 되던 문제)
    ch, t0 = challenge(), 1.0
    w = word_windows(ch, t0, 0.4, 0.5)
    t = np.arange(150) / FPS
    mar = np.full(150, 0.05)
    for i in range(3):
        mar += 0.4 * np.exp(-((t - (t0 + i + 0.4 + 0.94)) / 0.12) ** 2)   # 구간 끝 0.06초 전
    r = mar_predict(make_utt(mar), ch.words, w, thr=0.5)
    assert r.per_word_match == [True, True, True]


def test_check_segments_assigns_each_peak_once():
    from src.lipreading.mar import check_segments

    x = np.zeros(60)
    x[19:22] = [0.3, 0.5, 0.3]              # 프레임 20, 두 구간 경계
    segs = check_segments(x, [(0, 20), (20, 40), (40, 60)], {"smooth": 1, "min_range": 0.1})
    assert [s.peaks for s in segs] == [0, 1, 0] and segs[1].peak_frames == [20]


def test_mar_predict_rejects_missing_syllables():
    # 단어 3개 중 1개만 말한 영상 -> 나머지 구간에 입 열림이 없어 탈락
    ch, t0 = challenge(), 1.0
    w = word_windows(ch, t0, 0.4, 0.5)
    one_only = speaking_mar(1, t0, 1.0, 0.4, 6.0)
    r = mar_predict(make_utt(one_only), ch.words, w, thr=0.5)
    assert r.per_word_match == [True, False, False] and not r.passed


def test_predict_uses_given_classifier(monkeypatch):
    seen = {}

    def fake(clips, audio_clips=None):
        seen["n"] = len(clips)
        return np.eye(9)[[3, 7, 1]]

    r = predict(make_utt(np.zeros(150)), challenge(), 1.0, classifier=fake)
    assert seen["n"] == 3 and r.passed and r.challenge_score > 0.99 and r.method == "model"


def test_predict_falls_back_to_mar_without_checkpoint(monkeypatch):
    import importlib

    P = importlib.import_module("src.lipreading.predict")  # 패키지가 같은 이름의 함수를 내보내므로 모듈을 직접 가져온다
    monkeypatch.setattr(P, "_default_classifier", lambda _ckpt: None)
    r = predict(make_utt(speaking_mar(3, 1.0, 1.0, 0.4, 6.0)), challenge(), 1.0)
    assert r.method == "mar" and r.passed


def test_mar_rejects_too_many_openings_for_word():
    # 2음절 단어(4 두부) 구간에서 입을 5번 열면 다른 말을 한 것으로 본다 (허용: 1 ~ 2 + extra_peaks 1)
    from src.lipreading.mar import check_segments

    t = np.arange(25)
    many = 0.05 + sum(0.4 * np.exp(-((t - c) / 1.2) ** 2) for c in (2, 7, 12, 17, 22))
    one = 0.05 + 0.4 * np.exp(-((t - 12) / 3) ** 2)
    cfg = {"smooth": 1}
    assert not check_segments(many, [(0, 25)], cfg, [2])[0].passed
    assert check_segments(many, [(0, 25)], cfg, [4])[0].passed
    assert check_segments(one, [(0, 25)], cfg, [3])[0].passed      # 음절이 이어져 한 번만 열려도 통과


def test_other_word_lowers_challenge_score():
    # 챌린지 단어 대신 다른 말을 하면 모델이 "그 외" 에 확률을 주고 점수가 떨어진다
    from src.lipreading.predict import NUM_CLASSES, OTHER

    assert NUM_CLASSES == 9 and OTHER == 8
    probs = np.eye(NUM_CLASSES)[[3, OTHER, 1]] * 0.9 + 0.1 / NUM_CLASSES
    r = result_from_probs(probs, [3, 7, 1], thr=0.5)
    assert r.pred_words == [3, OTHER, 1] and r.per_word_match == [True, False, True] and not r.passed


def test_old_digit_checkpoint_is_ignored(tmp_path, monkeypatch):
    # 클래스 10개짜리 예전 숫자 모델은 단어 판정에 쓰지 않는다 (MAR 폴백 또는 다음 후보)
    import copy
    import importlib

    from src.common.config import load_config
    from src.lipreading.model import build_model, save_checkpoint

    P = importlib.import_module("src.lipreading.predict")
    cfg = copy.deepcopy(load_config("lipreading"))
    cfg.update(num_classes=10, crop_size=40, input_size=40, clip_frames=8)
    cfg["backend"].update(hidden=8, layers=1)
    cfg["audio"]["enabled"] = False
    save_checkpoint(tmp_path / "old.pt", build_model(cfg, pretrained=False), cfg)
    monkeypatch.setattr(P, "ROOT", tmp_path)
    P._default_classifier.cache_clear()
    try:
        assert P._default_classifier("old.pt") is None
        cfg["num_classes"] = 9
        save_checkpoint(tmp_path / "new.pt", build_model(cfg, pretrained=False), cfg)
        assert P._default_classifier("new.pt") is not None
    finally:
        P._default_classifier.cache_clear()
