# data/processed 의 .npz 를 훑어 발화 목록을 만든다 (파일명 규칙 파싱은 이 파일에서만)
# 파일명 규칙: <utt_type>[_<label>]_r<회차>.npz (docs/interface.md 2장)
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path

from src.common.config import PROCESSED_DIR
from src.common.types import UTT_TYPES

_NAME_RE = re.compile(r"^(?P<utt_type>[a-z]+)(?:_(?P<label>.+))?_r(?P<rep>\d+)$")


@dataclass(frozen=True)
class Record:
    path: Path
    speaker_id: str
    session: str
    utt_type: str
    label: str
    repeat: int


def parse_record(path: Path, root: Path) -> Record | None:
    m = _NAME_RE.match(path.stem)
    if m is None or m["utt_type"] not in UTT_TYPES:
        return None
    rel = path.relative_to(root).parts   # <speaker>/<session>/<file>
    if len(rel) < 3:
        return None
    return Record(path=path, speaker_id=rel[0], session=rel[1], utt_type=m["utt_type"],
                  label=m["label"] or m["utt_type"], repeat=int(m["rep"]))


def build_index(root: str | Path = PROCESSED_DIR, utt_type: str | None = None) -> list[Record]:
    root = Path(root)
    records = (parse_record(p, root) for p in sorted(root.rglob("*.npz")))
    return [r for r in records if r is not None and (utt_type is None or r.utt_type == utt_type)]


def split_by_speaker(records: list[Record], val_ratio: float = 0.15, test_ratio: float = 0.15,
                     seed: int = 42) -> dict[str, list[Record]]:
    # 같은 화자가 train/val/test 에 섞이면 점수가 부풀려지므로 화자 단위로 나눈다
    speakers = sorted({r.speaker_id for r in records})
    random.Random(seed).shuffle(speakers)
    n_test = int(round(len(speakers) * test_ratio))
    n_val = int(round(len(speakers) * val_ratio))
    group = {}
    for i, s in enumerate(speakers):
        group[s] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    out = {"train": [], "val": [], "test": []}
    for r in records:
        out[group[r.speaker_id]].append(r)
    return out
