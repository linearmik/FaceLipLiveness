# 고정 문장 개인화 평가: 사람마다 본인 발화 앞 n개로 등록, 나머지 본인 vs 모방 발화로 평가
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from src.common.metrics import eer
from src.common.types import Utterance
from src.personalization.base import Personalizer
from src.personalization.dtw import is_genuine, owner_of
from src.preprocess import load_utterance


def load_fixed_utterances(data_dir: str | Path, min_valid: float = 0.8) -> list[tuple[Path, Utterance]]:
    out = []
    for p in sorted(Path(data_dir).rglob("fixed*.npz")):
        u = load_utterance(p)
        if u.is_usable(min_valid):
            out.append((p, u))
    return out


def run_evaluation(model: Personalizer, utts: list[tuple[Path, Utterance]],
                   n_enroll: int = 5, log=print) -> list[dict]:
    # kind: genuine(본인) / mimic(모방) / other(다른 사람이 자기 문장을 말함, 쉬운 공격이라 참고용)
    genuine, mimic = defaultdict(list), defaultdict(list)
    for p, u in sorted(utts, key=lambda x: x[1].meta.get("recorded_at", 0)):
        (genuine if is_genuine(u) else mimic)[owner_of(u)].append((p, u))

    rows = []
    for owner, items in sorted(genuine.items()):
        if len(items) <= n_enroll:
            log(f"[skip] {owner}: 본인 발화 {len(items)}개 (등록 {n_enroll}개 + 평가용이 필요)")
            continue
        model.enroll(owner, [u for _, u in items[:n_enroll]])
        tests = [("genuine", p, u) for p, u in items[n_enroll:]]
        tests += [("mimic", p, u) for p, u in mimic.get(owner, [])]
        tests += [("other", p, u) for o, its in genuine.items() if o != owner for p, u in its]
        for kind, p, u in tests:
            s = model.score(owner, u)
            rows.append({"owner": owner, "kind": kind, "speaker": u.speaker_id,
                         "distance": s.distance, "score": s.score, "file": str(p)})
    return rows


def pick_scores(rows: list[dict], owner: str | None = None, kind: str | None = None) -> np.ndarray:
    return np.array([r["score"] for r in rows
                     if (owner is None or r["owner"] == owner) and (kind is None or r["kind"] == kind)])


def summarize(rows: list[dict]) -> dict:
    # 사람별 + 전체 EER (모방 기준, 타문장 기준), 전체 EER 임계값 포함
    per_owner = {}
    for owner in sorted({r["owner"] for r in rows}):
        g, m, o = (pick_scores(rows, owner, k) for k in ("genuine", "mimic", "other"))
        per_owner[owner] = {"n_genuine": len(g), "n_mimic": len(m),
                            "eer_mimic": eer(g, m)[0], "eer_other": eer(g, o)[0]}
    g, m, o = (pick_scores(rows, kind=k) for k in ("genuine", "mimic", "other"))
    e, t = eer(g, m)
    return {"per_owner": per_owner, "n_genuine": len(g), "n_mimic": len(m),
            "eer_mimic": e, "threshold": t, "eer_other": eer(g, o)[0]}
