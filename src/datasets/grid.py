# GRID corpus: 단어 정렬(.align) 파싱, 숫자 구간 자르기
from __future__ import annotations

import math
import re
from pathlib import Path

from src.common.types import Utterance

DIGIT_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
}
_SPEAKER_DIR = re.compile(r"^s(\d+)$")


def parse_align(path: str | Path) -> list[tuple[float, float, str]]:
    rows = []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) == 3:
            rows.append((float(parts[0]), float(parts[1]), parts[2].lower()))
    if not rows:
        return []
    scale = 1000.0 if max(r[1] for r in rows) > 1000 else 1.0  # GRID 원본은 프레임 x 1000 단위
    return [(a / scale, b / scale, w) for a, b, w in rows]


def digit_segments(align: list[tuple[float, float, str]]) -> list[tuple[int, float, float]]:
    return [(DIGIT_WORDS[w], a, b) for a, b, w in align if w in DIGIT_WORDS]


def speaker_id(path: str | Path) -> str | None:
    # .../s7/... -> "G07"
    for part in reversed(Path(path).parts):
        m = _SPEAKER_DIR.match(part)
        if m:
            return f"G{int(m.group(1)):02d}"
    return None


def index_files(root: str | Path, exts: set[str]) -> dict[tuple[str, str], Path]:
    out: dict[tuple[str, str], Path] = {}
    for p in Path(root).rglob("*"):
        if p.suffix.lower() in exts:
            spk = speaker_id(p.parent)
            if spk:
                out[(spk, p.stem)] = p
    return out


def cut_segment(utt: Utterance, start: float, end: float, margin: int = 2,
                **overrides) -> Utterance:
    s = max(0, math.floor(start) - margin)
    e = min(utt.num_frames, math.ceil(end) + margin)
    if e <= s:
        raise ValueError(f"빈 구간: {start}~{end} (T={utt.num_frames})")
    fields = dict(
        roi=utt.roi[s:e].copy(), lip_lm=utt.lip_lm[s:e].copy(), valid=utt.valid[s:e].copy(),
        utt_type=utt.utt_type, label=utt.label, speaker_id=utt.speaker_id,
        fps=utt.fps, meta={**utt.meta, "segment_frames": [s, e]},
    )
    fields.update(overrides)
    return Utterance(**fields)
