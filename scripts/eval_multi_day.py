# 여러 명 다른 날 평가: 예전 날 숫자 영상으로 등록 -> 가장 최근 날의 챌린지 영상으로 인증 (실제 사용과 같은 방식)
from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.auth import split_challenge  # noqa: E402
from src.common.config import load_config  # noqa: E402
from src.common.metrics import eer  # noqa: E402
from src.personalization import load_default_personalizer  # noqa: E402
from src.preprocess import load_utterance  # noqa: E402


def load_all(root: Path, min_valid: float):
    # {화자: {세션: {"digit": {숫자: [발화]}, "challenge": [발화]}}}
    out = defaultdict(lambda: defaultdict(lambda: {"digit": defaultdict(list), "challenge": []}))
    for p in sorted(root.rglob("*.npz")):
        if not p.name.startswith(("digit_", "challenge_")):
            continue
        u = load_utterance(p)
        if not u.is_usable(min_valid):
            continue
        sess = p.parent.name
        if u.utt_type == "digit" and u.label.isdigit():
            out[u.speaker_id][sess]["digit"][int(u.label)].append(u)
        elif u.utt_type == "challenge" and u.meta.get("prompt_onsets_sec"):
            out[u.speaker_id][sess]["challenge"].append(u)
    return out


def full(digits: dict, k: int) -> bool:
    return all(len(digits[d]) >= min(k, 2) for d in range(10))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/processed"))
    ap.add_argument("--methods", default="dtw,siamese,ensemble")
    ap.add_argument("--n-enroll", type=int, default=3, help="세션마다 숫자당 등록 발화 수")
    ap.add_argument("--n-impostor", type=int, default=5, help="챌린지 영상이 없는 타인: 챌린지 1개당 숫자 영상 조합 수")
    ap.add_argument("--min-valid", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results/multi_day"))
    args = ap.parse_args()

    seg = load_config("personalization").get("segment", {})
    delay, tail = seg.get("delay_sec", 0.4), seg.get("tail_sec", 1.0)
    data = load_all(Path(args.data), args.min_valid)
    k = args.n_enroll

    plans = {}
    for spk, sessions in sorted(data.items()):
        names = sorted(sessions)
        tests = [s for s in names if sessions[s]["challenge"]]
        if not tests:
            continue
        test = tests[-1]
        before = [s for s in names if s < test and full(sessions[s]["digit"], k)]
        if not before:
            continue
        conds = {"① 첫날만": [before[0]]}
        if len(before) > 1:
            conds["② 이전 날 전부"] = before
        if full(sessions[test]["digit"], k):
            conds["③ 이전 날 + 당일"] = before + [test]
        plans[spk] = (test, conds)
    if not plans:
        sys.exit("예전 날 숫자 영상과 그 뒤 날짜의 챌린지 영상이 있는 화자가 없습니다.")
    speakers = sorted(data)
    print(f"테스트 화자 {len(plans)}명 (반응 지연 {delay}초)")
    for spk, (test, conds) in plans.items():
        print(f"  {spk}: 테스트 {test} 챌린지 {len(data[spk][test]['challenge'])}개 | "
              + ", ".join(f"{c} = {'+'.join(s[4:8] for s in ss)}" for c, ss in conds.items()))

    def segments(c):
        return split_challenge(c, list(c.meta.get("words", c.meta.get("digits"))), c.meta["prompt_onsets_sec"],
                               c.meta["prompt_durations_sec"], tail, delay)

    seg_cache = {id(c): segments(c) for spk in data for s in data[spk].values() for c in s["challenge"]}
    all_conds = ["① 첫날만", "② 이전 날 전부", "③ 이전 날 + 당일"]
    rows = []
    for method in args.methods.split(","):
        print(f"\n[{method}]")
        for cname in all_conds:
            todo = {s: (t, c[cname]) for s, (t, c) in plans.items() if cname in c}
            if not todo:
                continue
            model = load_default_personalizer(method)
            for spk, (_, sess) in todo.items():
                for d in range(10):
                    utts = [u for s in sess for u in data[spk][s]["digit"][d][:k]]
                    if len(utts) >= 2:
                        model.enroll(f"{spk}:{d}", utts)
            rng = random.Random(args.seed)
            gen, imp, per = [], [], {}
            for owner, (test, _) in todo.items():
                score = lambda segs: float(np.mean([model.score(f"{owner}:{x.label}", x).score for x in segs]))
                g = [score(seg_cache[id(c)]) for c in data[owner][test]["challenge"]]
                src = defaultdict(list)  # 타인 점수 출처별: 다른 사람 이름 (챌린지) / 이름+조합 (숫자 영상 조합)
                for other in speakers:
                    if other == owner:
                        continue
                    clips = [c for s in data[other].values() for c in s["challenge"]]
                    if clips:
                        src[other] += [score(seg_cache[id(c)]) for c in clips]
                    else:
                        pool = {d: [u for s in data[other].values() for u in s["digit"][d]] for d in range(10)}
                        for c in data[owner][test]["challenge"]:
                            ds = list(c.meta.get("words", c.meta.get("digits")))
                            if all(pool[d] for d in ds):
                                for _ in range(args.n_impostor):
                                    src[f"{other}조합"].append(float(np.mean(
                                        [model.score(f"{owner}:{d}", rng.choice(pool[d])).score for d in ds])))
                i = [v for vs in src.values() for v in vs]
                gen += g
                imp += i
                per[owner] = (float(np.mean(g)), float(np.mean(i)), eer(g, i)[0], {k: float(np.mean(v)) for k, v in src.items()})
            e, thr = eer(gen, imp)
            frr = float(np.mean(np.array(gen) < thr))
            rows += [{"method": method, "enroll": cname, "speaker": s, "genuine_mean": a, "impostor_mean": b,
                      "eer_speaker": es, "eer_pooled": e, "threshold": thr} for s, (a, b, es, _) in per.items()]
            print(f"{cname}  합친 EER {e:.1%} (본인 {len(gen)}, 타인 {len(imp)})")
            for s, (a, b, es, by) in per.items():
                print(f"    {s}  EER {es:5.1%} | 본인 {a:.2f} | 타인 " + ", ".join(f"{k} {v:.2f}" for k, v in by.items()))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n결과: {out / 'summary.csv'}")
    print("사람별 EER 이 실제 인증과 같은 기준 (사람마다 따로 판단). 합친 EER 은 사람마다 점수 눈금이 달라 더 나쁘게 나옴")


if __name__ == "__main__":
    main()
