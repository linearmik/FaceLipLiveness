import sys
import types

import numpy as np
import pytest

from src.common.types import Challenge, FaceScore, FrameResult, Utterance
from src.voice import SR, VoicePersonalizer, crop, read_wav, sync_score, write_wav


def tone(freq, sec=2.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(sec * SR)) / SR
    return (0.3 * np.sin(2 * np.pi * freq * t) + rng.normal(0, 0.02, len(t))).astype(np.float32)


def fake_embed(audio, sr):
    # 화자 = 주파수라고 가정한 가짜 임베딩 (스펙트럼 32칸)
    spec = np.abs(np.fft.rfft(audio[:SR]))[:2000]
    e = np.add.reduceat(spec, np.arange(0, 2000, 62))[:32].astype(np.float32)
    return e / np.linalg.norm(e)


def test_wav_roundtrip_and_crop(tmp_path):
    x = tone(220)
    write_wav(tmp_path / "a.wav", x)
    y, sr = read_wav(tmp_path / "a.wav")
    assert sr == SR and len(y) == len(x) and np.abs(x - y).max() < 1e-3
    assert len(crop(x, SR, offset_sec=-0.5, start_sec=1.0)) == len(x) - int(1.5 * SR)
    assert len(crop(x, SR, offset_sec=0.5, start_sec=1.0, end_sec=1.5)) == int(0.5 * SR)


def test_voice_personalizer_separates_and_updates(tmp_path):
    p = VoicePersonalizer(fake_embed, threshold=0.9, chunk_sec=0)
    p.enroll("A", [tone(200, seed=i) for i in range(3)])
    p.enroll("B", [tone(600, seed=i) for i in range(3)])
    assert p.score("A", tone(200, seed=9)).score > p.score("A", tone(600, seed=9)).score
    assert p.score("A", tone(200, seed=9)).method == "voice"
    for k in range(5):
        p.add_templates("A", [tone(205, seed=20 + k)], max_templates=6)
    assert len(p.clips["A"]) == 6 and p.n_base["A"] == 3
    p.save(tmp_path / "v.npz")
    q = VoicePersonalizer(fake_embed)
    q.load_templates(tmp_path / "v.npz")
    u = tone(210, seed=7)
    assert abs(p.score("A", u).score - q.score("A", u).score) < 1e-6 and q.n_base["A"] == 3


def talking(seed, n=100, fps=25.0, offset=0.0):
    # 입이 열릴 때 소리가 커지는 가짜 발화: 입 벌림과 소리 크기가 같은 모양
    rng = np.random.default_rng(seed)
    env = np.clip(np.convolve(rng.random(n) > 0.7, np.ones(6) / 6, "same"), 0, 1)
    lm = np.zeros((n, 40, 2), np.float32)
    lm[:, 2, 1] = 0.02 + 0.1 * env + rng.normal(0, 0.003, n)
    k = np.repeat(env, int(SR / fps))
    audio = (k * np.sin(np.arange(len(k)) * 0.3) + rng.normal(0, 0.005, len(k))).astype(np.float32)
    pad = int(round(-offset * SR))
    audio = np.concatenate([np.zeros(max(0, pad), np.float32), audio])
    return lm, audio


def test_sync_high_for_own_audio_low_for_other():
    lm, audio = talking(1, offset=-0.3)
    _, other = talking(2, offset=-0.3)
    valid = np.ones(len(lm), bool)
    own, lag = sync_score(lm, valid, 25.0, audio, SR, -0.3)
    dub, _ = sync_score(lm, valid, 25.0, other, SR, -0.3)
    assert own > 0.8 and abs(lag) <= 1 and dub < own - 0.3


def test_authenticator_voice_flow(tmp_path, monkeypatch):
    import src
    fake = types.ModuleType("src.face")
    fake.enroll = lambda user_id, faces: None
    fake.verify = lambda user_id, faces: FaceScore(user_id, 0.9, 0.85, True)
    monkeypatch.setitem(sys.modules, "src.face", fake)
    monkeypatch.setattr(src, "face", fake, raising=False)
    import src.lipreading
    monkeypatch.setattr(src.lipreading, "predict", lambda *a, **k: None)  # 립리딩은 따로 테스트 (여기서는 건너뜀)
    from src.auth import Authenticator
    auth = Authenticator(personalizer=VoicePersonalizer(fake_embed), templates_path=tmp_path / "voice.npz",
                         audit_path=tmp_path / "audit.sqlite")
    auth.thr.personal_thr, auth.thr.sync_thr = 0.0, 0.5
    auth.sync_cfg = {"method": "envelope", "max_lag_frames": 5}  # SyncNet 가중치 없이 흐름만 확인
    auth.enroll("S001", [np.zeros(1)], audios=[tone(200, seed=i) for i in range(3)])
    lm, audio = talking(3, offset=-0.3)
    utt = Utterance(roi=np.zeros((len(lm), 96, 96), np.uint8), lip_lm=lm, valid=np.ones(len(lm), bool),
                    utt_type="challenge", label="372", speaker_id="S001")
    frames = [FrameResult(face_found=True, timestamp=i / 25, aligned_face=np.zeros((112, 112, 3), np.uint8),
                          sharpness=50.0, yaw=0.0) for i in range(len(lm))]
    ch = Challenge("c1", [3, 7, 2], "삼 칠 이", 1.0, 0.0, float("inf"))
    d, updated = auth.authenticate("S001", utt, frames, ch, [0.5, 1.5, 2.5], [1.0] * 3,
                                   audio=audio, sr=SR, audio_offset=-0.3)
    assert d.accepted and d.scores["sync"] > 0.5 and d.scores["personal_method"] == "voice" and updated
    _, other = talking(4, offset=-0.3)
    d2, _ = auth.authenticate("S001", utt, frames, ch, [0.5, 1.5, 2.5], [1.0] * 3, update=False,
                              audio=other, sr=SR, audio_offset=-0.3)
    assert "AV_SYNC_FAIL" in d2.reasons
    d3, _ = auth.authenticate("S001", utt, frames, ch, [0.5, 1.5, 2.5], [1.0] * 3, update=False)
    assert "PERSONAL_MISMATCH" in d3.reasons and "AV_SYNC_FAIL" in d3.reasons


def test_trim_and_chunked_enroll():
    from src.voice import trim_silence
    x = np.concatenate([np.zeros(SR, np.float32), tone(300, 0.5), np.zeros(SR, np.float32), tone(300, 0.5)])
    t = trim_silence(x, SR)
    assert 1.0 * SR <= len(t) <= 1.6 * SR
    clips = [np.concatenate([np.zeros(SR, np.float32), tone(200, 0.5, seed=i), np.zeros(SR, np.float32)])
             for i in range(12)]
    p = VoicePersonalizer(fake_embed, chunk_sec=3.0)
    p.enroll("A", clips)
    assert p.n_base["A"] == 2 and p.clips["A"].shape[0] == 2


def test_syncnet_shapes_without_weights():
    pytest.importorskip("torch")
    pytest.importorskip("python_speech_features")
    from src.voice import syncnet as sn
    m = sn._build().eval()
    rng = np.random.default_rng(0)
    crops = rng.integers(0, 255, (30, 224, 224, 3)).astype(np.uint8)
    lip, aud = sn.lip_feats(crops, m), sn.aud_feats(tone(200, 1.5), SR, 0.0, len(crops), m)
    assert lip.shape[1] == aud.shape[1] == 1024 and len(lip) == 26
    conf, off = sn.conf_from_feats(lip, aud)
    assert conf >= 0 and -15 <= off <= 15
    assert sn.face_crop(np.zeros((480, 640, 3), np.uint8), np.array([200, 100, 400, 350])).shape == (224, 224, 3)
