"""Utterance <-> .npz 저장/불러오기."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.common.types import Utterance


def save_utterance(path: str | Path, utt: Utterance) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        roi=utt.roi,
        lip_lm=utt.lip_lm,
        valid=utt.valid,
        fps=np.float32(utt.fps),
        utt_type=utt.utt_type,
        label=utt.label,
        speaker_id=utt.speaker_id,
        meta=json.dumps(utt.meta, ensure_ascii=False),
    )


def load_utterance(path: str | Path) -> Utterance:
    with np.load(path, allow_pickle=False) as z:
        return Utterance(
            roi=z["roi"],
            lip_lm=z["lip_lm"],
            valid=z["valid"],
            fps=float(z["fps"]),
            utt_type=str(z["utt_type"]),
            label=str(z["label"]),
            speaker_id=str(z["speaker_id"]),
            meta=json.loads(str(z["meta"])),
        )
