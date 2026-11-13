# 숫자 단위 개인화 평가 공용 함수 (eval_personalization_digits.py, cv_personalization.py, compare_methods.py)
from __future__ import annotations

import random
from collections import defaultdict

import numpy as np

from src.challenge import pick_digits
from src.common.metrics import eer


def score_digits(model, data: dict, n_enroll: int, impostor_per_speaker: int, rng: random.Random,
                 log=print) -> tuple[dict, list[str], list[dict], dict]:
    # 화자별 숫자마다 앞 n_enroll 개로 등록, 나머지 본인 발화와 같은 숫자를 말한 타인 발화를 채점
    tests: dict[tuple[str, int], list] = {}
    for spk, digits in data.items():
        for d, utts in digits.items():
            if len(utts) > n_enroll:
                model.enroll(f"{spk}:{d}", utts[:n_enroll])
                tests[(spk, d)] = utts[n_enroll:]
    owners = sorted({spk for spk, _ in tests})

    digit_rows: list[dict] = []
    scores: dict[tuple, list[float]] = defaultdict(list)  # (owner, digit, attacker) -> scores
    for (owner, d), utts in sorted(tests.items()):
        key = f"{owner}:{d}"
        cands = [("genuine", owner, u) for u in utts]
        for other, digits in data.items():
            if other != owner and d in digits:
                pool = digits[d]
                cands += [("impostor", other, u) for u in rng.sample(pool, min(impostor_per_speaker, len(pool)))]
        for kind, attacker, u in cands:
            s = model.score(key, u).score
            digit_rows.append({"owner": owner, "digit": d, "kind": kind, "speaker": attacker, "score": s})
            scores[(owner, d, attacker)].append(s)
        if log and d == max(dd for (o, dd) in tests if o == owner):
            log(f"  채점 완료 {owner}")
    return tests, owners, digit_rows, scores


def challenge_rows(tests: dict, owners: list[str], scores: dict, n_digits: int, n_seq: int,
                   rng: random.Random) -> list[dict]:
    # 실제 인증처럼 랜덤 챌린지를 뽑아 숫자별 점수를 평균
    rows = []
    for owner in owners:
        have = {d for (o, d) in tests if o == owner}
        others = [o for o in owners if o != owner]
        for _ in range(n_seq):
            ds = pick_digits(n_digits, rng=rng)
            if not set(ds) <= have:
                continue
            tag = "".join(map(str, ds))
            rows.append({"seq_len": n_digits, "owner": owner, "kind": "genuine", "speaker": owner, "digits": tag,
                         "score": float(np.mean([rng.choice(scores[(owner, d, owner)]) for d in ds]))})
            att = [o for o in others if all(scores.get((owner, d, o)) for d in ds)]
            if att:
                a = rng.choice(att)
                rows.append({"seq_len": n_digits, "owner": owner, "kind": "impostor", "speaker": a, "digits": tag,
                             "score": float(np.mean([rng.choice(scores[(owner, d, a)]) for d in ds]))})
    return rows


def pick(rows: list[dict], kind: str, **f) -> list[float]:
    return [r["score"] for r in rows if r["kind"] == kind and all(r[k] == v for k, v in f.items())]


def bootstrap_eer(rows: list[dict], owners: list[str], n: int, rng: random.Random) -> tuple[float, float]:
    # 화자 단위로 다시 뽑아 EER 의 95% 구간 추정
    by_owner = defaultdict(lambda: ([], []))
    for r in rows:
        by_owner[r["owner"]][0 if r["kind"] == "genuine" else 1].append(r["score"])
    vals = []
    for _ in range(n):
        g, i = [], []
        for o in rng.choices(owners, k=len(owners)):
            g += by_owner[o][0]
            i += by_owner[o][1]
        vals.append(eer(g, i)[0])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def summarize(rows: list[dict], owners: list[str], n_bootstrap: int, rng: random.Random) -> dict:
    e, t = eer(pick(rows, "genuine"), pick(rows, "impostor"))
    lo = hi = float("nan")
    if n_bootstrap and len(owners) >= 3:
        lo, hi = bootstrap_eer(rows, owners, n_bootstrap, rng)
    po = [x for x in (eer(pick(rows, "genuine", owner=o), pick(rows, "impostor", owner=o))[0] for o in owners)
          if np.isfinite(x)]
    return {"eer": e, "thr": t, "lo": lo, "hi": hi,
            "owner_mean": float(np.mean(po)) if po else float("nan"),
            "owner_max": float(max(po)) if po else float("nan")}


def paired_bootstrap_diff(rows_a: list[dict], rows_b: list[dict], owners: list[str], n: int,
                          rng: random.Random) -> dict:
    # 같은 화자 묶음을 두 방법에 똑같이 다시 뽑아 EER 차이(a - b)의 95% 구간 추정
    def split(rows):
        by = defaultdict(lambda: ([], []))
        for r in rows:
            by[r["owner"]][0 if r["kind"] == "genuine" else 1].append(r["score"])
        return by

    ba, bb = split(rows_a), split(rows_b)
    diffs = []
    for _ in range(n):
        sample = rng.choices(owners, k=len(owners))
        ga, ia, gb, ib = [], [], [], []
        for o in sample:
            ga += ba[o][0]
            ia += ba[o][1]
            gb += bb[o][0]
            ib += bb[o][1]
        diffs.append(eer(ga, ia)[0] - eer(gb, ib)[0])
    diffs = np.array(diffs)
    full = eer(pick(rows_a, "genuine"), pick(rows_a, "impostor"))[0] - eer(pick(rows_b, "genuine"), pick(rows_b, "impostor"))[0]
    return {"diff": float(full), "lo": float(np.percentile(diffs, 2.5)), "hi": float(np.percentile(diffs, 97.5)),
            "p_not_better": float(np.mean(diffs <= 0))}
