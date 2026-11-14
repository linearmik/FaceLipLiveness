import numpy as np

from src.common.metrics import eer
from src.common.types import Utterance
from src.personalization.dtw import DTWPersonalizer, dtw_distance, features, is_genuine, owner_of


def lip_motion(speaker: int, n: int, rng, speed: float = 1.0) -> np.ndarray:
    # 사람마다 입 벌림 크기와 리듬이 다른 가짜 입술 좌표 (n, 40, 2)
    t = np.linspace(0, 1, n) ** speed
    base = np.stack([np.cos(np.linspace(0, 2 * np.pi, 40)), np.sin(np.linspace(0, 2 * np.pi, 40))], -1) * 0.2
    amp = 0.05 + 0.04 * speaker
    open_ = amp * np.sin(2 * np.pi * (2 + speaker) * t)[:, None, None]
    lm = base[None] + open_ * np.array([0.0, 1.0])
    return (lm + rng.normal(0, 0.003, lm.shape)).astype(np.float32)


def make_utt(speaker: int, label: str, rng) -> Utterance:
    n = int(rng.integers(60, 90))
    lm = lip_motion(speaker, n, rng, speed=rng.uniform(0.8, 1.25))
    return Utterance(roi=np.zeros((n, 96, 96), np.uint8), lip_lm=lm, valid=np.ones(n, bool),
                     utt_type="fixed", label=label, speaker_id=f"S{speaker:03d}")


def test_dtw_handles_speed_change():
    rng = np.random.default_rng(0)
    a = lip_motion(1, 60, rng).reshape(60, -1)
    slow = lip_motion(1, 90, rng).reshape(90, -1)
    other = lip_motion(3, 60, rng).reshape(60, -1)
    assert dtw_distance(a, slow) < dtw_distance(a, other)
    assert dtw_distance(a, a) == 0.0


def test_eer():
    assert eer([0.9, 0.8, 0.95], [0.1, 0.2, 0.3])[0] == 0.0
    assert 0.4 <= eer([0.5, 0.5], [0.5, 0.5])[0] <= 0.6


def test_owner_and_genuine():
    rng = np.random.default_rng(0)
    own = make_utt(1, "fixed", rng)
    mimic = make_utt(2, "S001", rng)
    assert owner_of(own) == "S001" and is_genuine(own)
    assert owner_of(mimic) == "S001" and not is_genuine(mimic)


def test_features_skip_lead_in():
    rng = np.random.default_rng(0)
    u = make_utt(1, "fixed", rng)
    u.meta = {"prompt_onsets_sec": [0.5]}
    assert len(features(u)) == u.num_frames - int(0.5 * u.fps)


def test_personalizer_separates_speakers(tmp_path):
    rng = np.random.default_rng(0)
    model = DTWPersonalizer()
    model.enroll("S001", [make_utt(1, "fixed", rng) for _ in range(5)])
    gen = [model.score("S001", make_utt(1, "fixed", rng)).score for _ in range(5)]
    imp = [model.score("S001", make_utt(3, "S001", rng)).score for _ in range(5)]
    assert min(gen) > max(imp)

    model.save(tmp_path / "t.npz")
    loaded = DTWPersonalizer.load(tmp_path / "t.npz")
    u = make_utt(1, "fixed", rng)
    assert abs(loaded.score("S001", u).score - model.score("S001", u).score) < 1e-9


def test_speaking_span_trims_closed_mouth():
    from src.personalization.dtw import speaking_span
    lm = np.zeros((40, 40, 2), np.float32)
    lm[:, 1, 1], lm[:, 2, 1] = -0.02, 0.02
    lm[15:22, 2, 1] = 0.15
    assert speaking_span(lm, margin=3) == (12, 25)


def test_features_trim_only_recordings():
    from src.common.types import Utterance
    n = 50
    lm = np.zeros((n, 40, 2), np.float32)
    lm[:, 1, 1], lm[:, 2, 1] = -0.02, 0.02
    lm[25:31, 2, 1] = 0.15
    u = Utterance(np.zeros((n, 96, 96), np.uint8), lm, np.ones(n, bool), "digit", "3", "S001")
    assert len(features(u)) == n
    u.meta = {"prompt_onsets_sec": [0.5]}
    assert len(features(u)) == (31 + 3) - (25 - 3)
