from __future__ import annotations

from src.common.config import ROOT, load_config, load_thresholds
from src.personalization.base import Personalizer
from src.personalization.dtw import DTWPersonalizer

__all__ = ["DTWPersonalizer", "Personalizer", "load_default_personalizer"]


def load_default_personalizer(method: str | None = None, threshold: float | None = None):
    # configs/personalization.yaml 의 model 로 개인화 모델 생성 (샴, 앙상블은 torch 필요)
    cfg = load_config("personalization")
    method = method or cfg.get("model", "dtw")
    thr = load_thresholds().personal_thr if threshold is None else threshold
    if method == "voice":
        from src.voice import VoicePersonalizer
        from src.voice.embed import EcapaEmbedder
        v = cfg.get("voice", {})
        emb = EcapaEmbedder(v.get("source", "speechbrain/spkrec-ecapa-voxceleb"), ROOT / v.get("savedir", "models/ecapa"))
        return VoicePersonalizer(emb, thr, v.get("template", "mean"), v.get("chunk_sec", 3.0), v.get("trim", True))
    feat = cfg["dtw"].get("feat", "pos")
    mu = sd = None
    if feat == "posvel":
        from src.personalization.siamese import load_checkpoint
        _, ckpt = load_checkpoint(ROOT / cfg["siamese"]["model"])
        mu, sd = ckpt["mu"], ckpt["sd"]
    dtw = DTWPersonalizer(threshold=thr, band=cfg["dtw"]["band"], feat=feat, mu=mu, sd=sd)
    if method == "dtw":
        return dtw
    from src.personalization.siamese import SiamesePersonalizer
    siam = SiamesePersonalizer(ROOT / cfg["siamese"]["model"], threshold=thr,
                               template=cfg["siamese"].get("template", "mean"))
    if method == "siamese":
        return siam
    if method != "ensemble":
        raise ValueError(f"model 은 voice, dtw, siamese, ensemble 중 하나: {method}")
    from src.personalization.ensemble import EnsemblePersonalizer, load_calib
    calib, w = load_calib(ROOT / cfg["ensemble"]["calib"])
    return EnsemblePersonalizer(dtw, siam, calib, w, thr)
