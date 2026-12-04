import copy

import numpy as np
import pytest
import torch

from src.common.config import ROOT, load_config
from src.common.types import Challenge, Utterance
from src.data import Record
from src.lipreading.audio import (FRAMES_PER_SEC, SAMPLE_RATE, AudioFrontend, AudioTrack, audio_window,
                                  load_olkavs_audio_frontend, load_wav, resample, save_wav, voice_activity)
from src.lipreading.dataset import WordClipDataset, WordSample, audio_path_for, load_samples
from src.lipreading.model import build_model, load_checkpoint, save_checkpoint, set_frontend_trainable
from src.lipreading.predict import word_windows, mar_predict, predict
from src.lipreading.train import fit, predict_samples

AV_WEIGHTS = ROOT / "models" / "olkavs" / "audio_visual.pt"


def small_cfg(audio=True):
    cfg = copy.deepcopy(load_config("lipreading"))
    cfg.update(crop_size=40, input_size=40, clip_frames=8)
    cfg["backend"].update(hidden=16, layers=1)
    cfg["train"].update(epochs=2, freeze_epochs=1, batch_size=4)
    cfg["audio"]["enabled"] = audio
    return cfg


def tone(sec: float, sr: int = 16000, start: float = 0.0, length: float | None = None, amp: float = 0.3) -> AudioTrack:
    # 조용한 잡음 위에 [start, start+length) 동안 220 Hz 소리
    t = np.arange(int(sec * sr)) / sr
    x = np.random.default_rng(0).normal(0, 0.002, len(t))
    on = (t >= start) & (t < start + (length if length is not None else sec))
    x[on] += amp * np.sin(2 * np.pi * 220 * t[on])
    return AudioTrack(x.astype(np.float32), sr)


def utt(n=40, label="3", spk="S001", lm=None):
    rng = np.random.default_rng(int(label))
    return Utterance(rng.integers(0, 255, (n, 48, 48), dtype=np.uint8),
                     np.zeros((n, 40, 2), np.float32) if lm is None else lm, np.ones(n, bool), "digit", label, spk,
                     meta={"prompt_onsets_sec": [0.4], "prompt_durations_sec": [0.4]})


# ---------------------------------------------------------------- 오디오 프런트엔드 / 파일

def test_audio_frontend_outputs_30fps():
    with torch.no_grad():
        y = AudioFrontend().eval()(torch.zeros(1, 1, 2 * SAMPLE_RATE))
    assert y.shape == (1, 2 * FRAMES_PER_SEC, 512)


@pytest.mark.skipif(not AV_WEIGHTS.exists(), reason="models/olkavs/audio_visual.pt 가 없음 (git 제외 파일)")
def test_load_real_audio_weights_strict():
    m = load_olkavs_audio_frontend(AV_WEIGHTS)
    with torch.no_grad():
        y = m(torch.randn(1, 1, SAMPLE_RATE))
    assert y.shape == (1, 30, 512) and torch.isfinite(y).all()


def test_wav_roundtrip_and_resample(tmp_path):
    tr = tone(1.0)
    save_wav(tmp_path / "a.wav", tr)
    back = load_wav(tmp_path / "a.wav")
    assert back.sr == 16000 and np.allclose(back.samples, tr.samples, atol=1e-4)
    r = resample(back, SAMPLE_RATE)
    assert len(r.samples) == SAMPLE_RATE
    peak = np.argmax(np.abs(np.fft.rfft(r.samples))) * r.sr / len(r.samples)
    assert abs(peak - 220) < 2


def test_audio_window_pads_outside_with_zeros():
    tr = AudioTrack(np.ones(SAMPLE_RATE, np.float32), SAMPLE_RATE)
    w = audio_window(tr, -0.5, 1.0)
    assert len(w) == SAMPLE_RATE and w[: SAMPLE_RATE // 2 - 1].max() == 0 and w[-10:].min() == 1


def test_voice_activity_per_span():
    tr = tone(3.0, start=1.0, length=0.3)
    assert voice_activity(tr, [(0.0, 0.9), (0.9, 0.6), (2.0, 0.9)]) == [False, True, False]


# ---------------------------------------------------------------- 모델

def test_av_model_with_and_without_audio():
    m = build_model(small_cfg(), pretrained=False).eval()
    x, a = torch.zeros(2, 3, 8, 40, 40), torch.randn(2, 1, round(8 / 25 * SAMPLE_RATE))
    with torch.no_grad():
        assert m(x, a, torch.tensor([True, False])).shape == (2, 9)
        assert m(x).shape == (2, 9)          # 음성 없이도 동작 (통합 인증)
    assert m.uses_audio and m.gru.input_size == 1024


def test_missing_audio_equals_zero_audio():
    m = build_model(small_cfg(), pretrained=False).eval()
    x, a = torch.randn(1, 3, 8, 40, 40), torch.randn(1, 1, round(8 / 25 * SAMPLE_RATE))
    with torch.no_grad():
        assert torch.allclose(m(x), m(x, a, torch.tensor([False])), atol=1e-6)


def test_frontend_freeze_covers_audio():
    m = build_model(small_cfg(), pretrained=False).train()
    set_frontend_trainable(m, False)
    assert not any(p.requires_grad for p in m.audio_frontend.parameters()) and not m.audio_frontend.training


def test_visual_only_config_has_no_audio():
    m = build_model(small_cfg(audio=False), pretrained=False)
    assert not m.uses_audio and m.gru.input_size == 512


def test_av_checkpoint_roundtrip(tmp_path):
    cfg = small_cfg()
    m = build_model(cfg, pretrained=False).eval()
    save_checkpoint(tmp_path / "m.pt", m, cfg)
    m2, _ = load_checkpoint(tmp_path / "m.pt")
    x, a = torch.randn(1, 3, 8, 40, 40), torch.randn(1, 1, round(8 / 25 * SAMPLE_RATE))
    with torch.no_grad():
        assert m2.uses_audio and torch.allclose(m(x, a), m2(x, a), atol=1e-6)


# ---------------------------------------------------------------- 데이터 / 학습

def test_dataset_cuts_audio_at_clip_time():
    # 영상 0.4~0.8초에 단어 표시, delay 0.2 -> 클립 중심 0.8초, 8프레임(0.32초) = 0.64~0.96초
    cfg = small_cfg()
    cfg["delay_sec"] = 0.2
    s = WordSample(utt(), 3, "S001", resample(tone(1.6, start=0.64, length=0.32), SAMPLE_RATE))
    x, a, has_a, y = WordClipDataset([s], False, cfg)[0]
    assert has_a and a.shape == (1, round(8 / 25 * SAMPLE_RATE)) and abs(float(a.std()) - 1) < 1e-3


def test_load_samples_finds_wav_next_to_raw_video(tmp_path):
    from src.preprocess.io import save_utterance

    proc, raw = tmp_path / "processed", tmp_path / "raw"
    for name, with_wav in (("word_3_r1", True), ("word_4_r1", False)):
        path = proc / "S001" / "s1" / f"{name}.npz"
        save_utterance(path, utt(label=name.split("_")[1]))
        if with_wav:
            (raw / "S001" / "s1").mkdir(parents=True, exist_ok=True)
            save_wav(raw / "S001" / "s1" / f"{name}.wav", tone(1.6))
    recs = [Record(p, "S001", "s1", "word", p.stem.split("_")[1], 1) for p in sorted(proc.rglob("*.npz"))]
    assert audio_path_for(recs[0], raw) == raw / "S001" / "s1" / "word_3_r1.wav"
    samples, _ = load_samples(recs, 0.8, raw)
    assert [s.audio is not None for s in samples] == [True, False]
    assert samples[0].audio.sr == SAMPLE_RATE


def test_fit_with_mixed_audio():
    cfg = small_cfg()
    train = [WordSample(utt(label=str(d), spk=s), d, s, resample(tone(1.6), SAMPLE_RATE) if d % 2 else None)
             for d in range(3) for s in ("S001", "S002")]
    model, hist = fit(train, [], cfg, pretrained=False, log=lambda *_: None)
    assert len(hist) == 2 and model.uses_audio
    assert predict_samples(model, train, cfg, "cpu").shape == (6, 9)


# ---------------------------------------------------------------- 추론

def challenge():
    return Challenge("c", [3, 7, 1], "", 1.0, 0.0, 15.0)


def test_predict_passes_audio_clips_to_classifier():
    seen = {}

    def fake(clips, audio_clips=None):
        seen["n_audio"] = None if audio_clips is None else [len(w) for w in audio_clips]
        return np.eye(9)[[3, 7, 1]]

    u = Utterance(np.zeros((150, 96, 96), np.uint8), np.zeros((150, 40, 2), np.float32), np.ones(150, bool),
                  "challenge", "371", "S001")
    predict(u, challenge(), 1.0, classifier=fake, audio=tone(6.0))
    n = load_config("lipreading")["clip_frames"]
    assert seen["n_audio"] == [round(n / 25 * SAMPLE_RATE)] * 3
    predict(u, challenge(), 1.0, classifier=fake)
    assert seen["n_audio"] is None


def test_mar_fallback_requires_voice_when_audio_given():
    from tests.test_lipreading_predict import make_utt, speaking_mar

    ch, t0 = challenge(), 1.0
    w = word_windows(ch, t0, 0.2, 0.5)
    u = make_utt(speaking_mar(3, t0, 1.0, 0.2, 6.0))       # 입은 세 번 열림
    assert mar_predict(u, ch.words, w, 0.5).passed            # 음성 없으면 입모양만으로 통과
    silent = tone(6.0, amp=0.0)
    assert not mar_predict(u, ch.words, w, 0.5, audio=silent).passed   # 입만 움직이고 소리 없음 -> 탈락
    voiced = AudioTrack(sum(tone(6.0, start=t0 + i + 0.3, length=0.5).samples for i in range(3)), 16000)
    assert mar_predict(u, ch.words, w, 0.5, audio=voiced).passed


def test_audio_buffer_places_blocks_by_time():
    from src.lipreading.mic import AudioBuffer

    buf = AudioBuffer(sr=10)
    buf.add(100.0, np.ones(10))          # 100.0 ~ 101.0 초
    buf.add(101.0, np.full(10, 2.0))     # 101.0 ~ 102.0 초
    tr = buf.track_between(100.5, 101.5)
    assert tr.samples.tolist() == [1.0] * 5 + [2.0] * 5
    assert buf.track_between(99.5, 100.0).samples.tolist() == [0.0] * 5   # 녹음 전 구간은 0
