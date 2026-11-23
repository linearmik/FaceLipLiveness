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


def test_paired_bootstrap_diff():
    import random
    from src.personalization.evaluate_digits import paired_bootstrap_diff
    rng = random.Random(0)
    owners = [f"G{i:02d}" for i in range(12)]
    def rows(sep):
        out = []
        for o in owners:
            out += [{"owner": o, "kind": "genuine", "score": 0.5 + sep + rng.random() * 0.3} for _ in range(20)]
            out += [{"owner": o, "kind": "impostor", "score": 0.3 + rng.random() * 0.3} for _ in range(20)]
        return out
    weak, strong = rows(0.0), rows(0.2)
    r = paired_bootstrap_diff(weak, strong, owners, 300, random.Random(1))
    assert r["diff"] > 0 and r["lo"] > 0 and r["p_not_better"] < 0.05
    same = paired_bootstrap_diff(weak, weak, owners, 100, random.Random(1))
    assert same["diff"] == 0 and same["lo"] <= 0 <= same["hi"]


def test_siamese_follows_personalizer_protocol(tmp_path):
    from src.personalization import Personalizer
    model = LipEncoder()
    mu, sd = np.zeros(160, np.float32), np.ones(160, np.float32)
    save_checkpoint(tmp_path / "m.pt", model, mu, sd, {"in_dim": 160, "hidden": 128, "emb": 64}, {})
    p: Personalizer = SiamesePersonalizer(tmp_path / "m.pt")
    p.enroll("S001:3", [utt(10, i) for i in range(3)])
    p.save(tmp_path / "templates.npz")
    q = SiamesePersonalizer(tmp_path / "m.pt")
    q.load_templates(tmp_path / "templates.npz")
    u = utt(12, 7)
    assert abs(p.score("S001:3", u).score - q.score("S001:3", u).score) < 1e-6


def _ckpt(tmp_path):
    save_checkpoint(tmp_path / "m.pt", LipEncoder(), np.zeros(160, np.float32), np.ones(160, np.float32),
                    {"in_dim": 160, "hidden": 128, "emb": 64}, {}, {"geo_aug": True})
    return tmp_path / "m.pt"


def test_nearest_template_matches_enrolled_clip(tmp_path):
    enrolled = [utt(10, i) for i in range(3)]
    ck = _ckpt(tmp_path)
    near = SiamesePersonalizer(ck, template="nearest")
    mean = SiamesePersonalizer(ck)
    near.enroll("G01:3", enrolled)
    mean.enroll("G01:3", enrolled)
    assert near.templates["G01:3"].shape == (3, 64) and mean.templates["G01:3"].shape == (1, 64)
    assert abs(near.score("G01:3", enrolled[1]).score - 1.0) < 1e-5
    assert near.score("G01:3", enrolled[1]).score >= mean.score("G01:3", enrolled[1]).score
    assert near.meta == {"geo_aug": True}


def test_nearest_templates_roundtrip(tmp_path):
    ck = _ckpt(tmp_path)
    p = SiamesePersonalizer(ck, template="nearest")
    p.enroll("A:1", [utt(10, i) for i in range(3)])
    p.enroll("B:1", [utt(9, i + 5) for i in range(2)])
    p.save(tmp_path / "t.npz")
    q = SiamesePersonalizer(ck)
    q.load_templates(tmp_path / "t.npz")
    assert q.template == "nearest" and q.templates["A:1"].shape == (3, 64) and q.templates["B:1"].shape == (2, 64)
    u = utt(12, 7)
    assert abs(p.score("A:1", u).score - q.score("A:1", u).score) < 1e-6


def test_geo_augment_keeps_shape_and_changes_opening():
    from src.personalization.train import augment, geo_augment
    rng = np.random.default_rng(0)
    x = seq_features(utt(20, 3))
    c = x[:, :80]
    g = geo_augment(c, rng)
    assert g.shape == c.shape and not np.allclose(g, c)
    y = augment(x, rng, np.ones(160, np.float32), geo=True)
    assert y.shape[1] == 160 and y.dtype == np.float32


def test_ensemble_calibration_and_alignment():
    from src.personalization.ensemble import calibrate, combine, fuse_rows
    rows = lambda gen, imp: ([{"owner": "A", "digit": 1, "kind": "genuine", "speaker": "A", "score": gen}] +
                             [{"owner": "A", "digit": 1, "kind": "impostor", "speaker": "B", "score": imp}])
    d, s = rows(0.6, 0.4), rows(0.9, 0.7)
    calib = {"dtw": calibrate(d), "siamese": calibrate(s)}
    assert abs(combine(0.6, 0.9, calib) - 0.95) < 0.01 and abs(combine(0.4, 0.7, calib) - 0.05) < 0.01
    f = fuse_rows(d, s, calib)
    assert f[0]["score"] > f[1]["score"] and f[0]["method"] == "ensemble"
    with pytest.raises(ValueError):
        fuse_rows(d, s[::-1], calib)


def test_ensemble_save_load_and_default(tmp_path, monkeypatch):
    from src.personalization import DTWPersonalizer, load_default_personalizer
    from src.personalization.ensemble import EnsemblePersonalizer
    ck = _ckpt(tmp_path)
    calib = {"dtw": {"imp": 0.3, "gen": 0.6}, "siamese": {"imp": 0.5, "gen": 0.9}}
    mk = lambda: EnsemblePersonalizer(DTWPersonalizer(), SiamesePersonalizer(ck, template="nearest"), calib)
    p = mk()
    p.enroll("S001:3", [utt(10, i) for i in range(3)])
    p.save(tmp_path / "lip.npz")
    q = mk()
    q.load_templates(tmp_path / "lip.npz")
    u = utt(12, 7)
    assert abs(p.score("S001:3", u).score - q.score("S001:3", u).score) < 1e-9
    assert isinstance(load_default_personalizer("dtw"), DTWPersonalizer)


def test_siamese_template_update_cap(tmp_path):
    ck = _ckpt(tmp_path)
    p = SiamesePersonalizer(ck, template="nearest")
    p.enroll("A:1", [utt(10, i) for i in range(3)])
    base = p.templates["A:1"].copy()
    for k in range(4):
        p.add_templates("A:1", [utt(10, 20 + k)], max_templates=5)
    assert p.templates["A:1"].shape == (5, 64) and np.allclose(p.templates["A:1"][:3], base)
    p.save(tmp_path / "t.npz")
    q = SiamesePersonalizer(ck)
    q.load_templates(tmp_path / "t.npz")
    assert q.n_base["A:1"] == 3 and q.templates["A:1"].shape == (5, 64)
    with pytest.raises(ValueError):
        m = SiamesePersonalizer(ck)
        m.enroll("A:1", [utt(10, 1), utt(10, 2)])
        m.add_templates("A:1", [utt(10, 3)])
