import copy

import numpy as np
import torch

from src.common.config import load_config
from src.common.types import Utterance
from src.lipreading.dataset import WordClipDataset, WordSample, make_input
from src.lipreading.evaluate import confusing_pairs
from src.lipreading.inputs import crop_clip
from src.lipreading.model import build_model, load_checkpoint, save_checkpoint, set_frontend_trainable
from src.lipreading.train import fit, predict_samples


def small_cfg():
    # 테스트는 CPU 에서 빨리 끝나도록 입력과 모델을 줄인다
    cfg = copy.deepcopy(load_config("lipreading"))
    cfg.update(crop_size=40, input_size=40, clip_frames=8)
    cfg["backend"].update(hidden=16, layers=1)
    cfg["train"].update(epochs=2, freeze_epochs=1, batch_size=4)
    return cfg


def sample(label: int, spk: str = "S001", n: int = 30) -> WordSample:
    rng = np.random.default_rng(label)
    roi = rng.integers(0, 255, (n, 48, 48), dtype=np.uint8)
    utt = Utterance(roi=roi, lip_lm=np.zeros((n, 40, 2), np.float32), valid=np.ones(n, bool),
                    utt_type="digit", label=str(label), speaker_id=spk)
    return WordSample(utt, label, spk)


def test_build_model_logits_shape():
    cfg = small_cfg()
    m = build_model(cfg, pretrained=False).eval()
    with torch.no_grad():
        assert m(torch.zeros(2, 3, 8, 40, 40)).shape == (2, 9)


def test_frozen_frontend_has_no_grad_and_bn_in_eval():
    m = build_model(small_cfg(), pretrained=False).train()
    set_frontend_trainable(m, False)
    assert not any(p.requires_grad for p in m.frontend.parameters())
    assert not m.frontend.training and m.gru.training
    set_frontend_trainable(m, True)
    assert all(p.requires_grad for p in m.frontend.parameters()) and m.frontend.training


def test_crop_center_and_random():
    clip = np.arange(96 * 96, dtype=np.int64).reshape(1, 96, 96)
    assert crop_clip(clip, 88).shape == (1, 88, 88)
    assert crop_clip(clip, 88)[0, 0, 0] == clip[0, 4, 4]
    assert crop_clip(clip, 88, np.random.default_rng(0)).shape == (1, 88, 88)


def test_dataset_train_and_eval_shapes():
    cfg = small_cfg()
    ds_tr = WordClipDataset([sample(3)], True, cfg)
    ds_ev = WordClipDataset([sample(3)], False, cfg)
    for ds in (ds_tr, ds_ev):
        x, a, has_a, y = ds[0]
        assert x.shape == (3, 8, 40, 40) and y == 3
        assert a.shape == (1, round(8 / 25 * 14400)) and not has_a   # 음성 없는 표본은 0 텐서
    # 평가 입력은 증강이 없으므로 항상 같아야 한다
    assert torch.equal(ds_ev[0][0], ds_ev[0][0])


def test_make_input_is_standardized():
    x = make_input(np.random.default_rng(0).integers(0, 255, (8, 48, 48), dtype=np.uint8), small_cfg())
    assert abs(float(x.mean())) < 1e-4 and abs(float(x.std()) - 1) < 1e-2


def test_fit_runs_and_returns_probs():
    cfg = small_cfg()
    train = [sample(d, s) for d in range(3) for s in ("S001", "S002")]
    model, hist = fit(train, [sample(1, "S003")], cfg, pretrained=False, log=lambda *_: None)
    assert len(hist) == 2 and hist[0]["frontend"] == "frozen" and hist[1]["frontend"] == "train"
    probs = predict_samples(model, train, cfg, "cpu")
    assert probs.shape == (6, 9) and np.allclose(probs.sum(1), 1, atol=1e-5)


def test_checkpoint_roundtrip(tmp_path):
    cfg = small_cfg()
    m = build_model(cfg, pretrained=False).eval()
    save_checkpoint(tmp_path / "m.pt", m, cfg, {"note": "x"})
    m2, cfg2 = load_checkpoint(tmp_path / "m.pt")
    x = torch.randn(1, 3, 8, 40, 40)
    with torch.no_grad():
        assert torch.allclose(m(x), m2(x))
    assert cfg2["input_size"] == 40


def test_confusing_pairs_ranks_by_rate():
    cm = np.zeros((10, 10), int)
    np.fill_diagonal(cm, 10)
    cm[1, 2], cm[2, 1] = 4, 2     # (4+2)/(14+12) = 0.23
    cm[6, 9] = 5                  # 5/(15+10) = 0.2
    cm[0, 5] = 1                  # 낮음
    assert confusing_pairs(cm, 0.15) == [[1, 2], [6, 9]]


def test_record_label_maps_words_other_and_digits(tmp_path):
    from src.data import Record
    from src.lipreading.dataset import record_label

    rec = lambda t, label: Record(tmp_path / "x.npz", "S001", "s1", t, label, 1)
    assert record_label(rec("word", "5"), 8) == 5
    assert record_label(rec("word", "other"), 8) == 8
    assert record_label(rec("word", "9"), 8) is None                  # 없는 단어 번호
    assert record_label(rec("digit", "3"), 8) is None                 # 기본: 예전 숫자 녹화는 안 씀
    assert record_label(rec("digit", "3"), 8, digits_as_other=True) == 8
    assert record_label(rec("challenge", "372"), 8, digits_as_other=True) is None
