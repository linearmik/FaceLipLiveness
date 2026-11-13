# ④ 립리딩 학습용 Dataset: digit 발화(.npz)를 29프레임 클립으로 변환
# 학습은 96 -> 88 랜덤 크롭 + 증강, 평가/인증은 중앙 크롭
from __future__ import annotations

from src.data import Record


class DigitClipDataset:
    def __init__(self, records: list[Record], train: bool, cfg: dict):
        self.records, self.train, self.cfg = records, train, cfg

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int):
        raise NotImplementedError
