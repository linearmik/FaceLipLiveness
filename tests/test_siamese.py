import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.common.types import Utterance  # noqa: E402
from src.personalization.data import split_speakers  # noqa: E402
from src.personalization.siamese import (  # noqa: E402
    LipEncoder, SiamesePersonalizer, collate, save_checkpoint, seq_features,
)


def utt(n: int, seed: int = 0) -> Utterance:
    rng = np.random.default_rng(seed)
    return Utterance(roi=np.zeros((n, 96, 96), np.uint8), lip_lm=rng.normal(0, 0.1, (n, 40, 2)).astype(np.float32),
                     valid=np.ones(n, bool), utt_type="digit", label="3", speaker_id="G01")


def test_seq_features_shape():
    assert seq_features(utt(12)).shape == (12, 160)


def test_encoder_ignores_padding():
    model = LipEncoder().eval()
    a = seq_features(utt(8, 1))
    mu, sd = np.zeros(160, np.float32), np.ones(160, np.float32)
    x1, m1 = collate([a], mu, sd)
    x2, m2 = collate([a, seq_features(utt(15, 2))], mu, sd)
    with torch.no_grad():
        e1 = model(x1, m1)[0]
        e2 = model(x2, m2)[0]
    assert torch.allclose(e1, e2, atol=1e-5)
    assert abs(float(e1.norm()) - 1.0) < 1e-5


def test_split_is_disjoint_and_deterministic():
    spk = [f"G{i:02d}" for i in range(33)]
    a, b = split_speakers(spk, 0.3, 0), split_speakers(spk, 0.3, 0)
    assert a == b and not set(a["train"]) & set(a["test"])
    assert len(a["test"]) == 10 and len(a["train"]) + len(a["test"]) == 33


def test_personalizer_roundtrip(tmp_path):
    model = LipEncoder()
    mu, sd = np.zeros(160, np.float32), np.ones(160, np.float32)
    save_checkpoint(tmp_path / "m.pt", model, mu, sd, {"in_dim": 160, "hidden": 128, "emb": 64},
                    {"train": ["G01"], "test": ["G02"]})
    p = SiamesePersonalizer(tmp_path / "m.pt")
    p.enroll("G01:3", [utt(10, i) for i in range(3)])
    s = p.score("G01:3", utt(11, 9))
    assert 0.0 <= s.score <= 1.0 and s.method == "siamese"
    assert p.split["test"] == ["G02"]


def test_kfold_covers_every_speaker_once():
    from src.personalization.data import kfold_splits
    spk = [f"G{i:02d}" for i in range(33)]
    folds = kfold_splits(spk, 3, 0)
    tested = [s for f in folds for s in f["test"]]
    assert sorted(tested) == sorted(spk)
    for f in folds:
        assert not set(f["train"]) & set(f["test"]) and len(f["train"]) + len(f["test"]) == 33
