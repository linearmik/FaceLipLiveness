# ④ 립리딩 학습 루프: 시드 고정, 화자 단위 split, 체크포인트와 설정을 함께 저장
from __future__ import annotations

from src.common.config import load_config, set_seed
from src.data import build_index, split_by_speaker


def train(cfg: dict | None = None) -> None:
    cfg = cfg or load_config("lipreading")
    set_seed(cfg["seed"])
    splits = split_by_speaker(build_index(utt_type="digit"), cfg["split"]["val_ratio"],
                              cfg["split"]["test_ratio"], cfg["seed"])
    raise NotImplementedError(f"학습 루프 (이현진), train={len(splits['train'])}건")
