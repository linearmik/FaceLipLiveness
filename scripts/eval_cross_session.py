# 다른 날 테스트: 한 사람의 두 녹화 세션으로 등록 조건(①~④)별 3자리 챌린지 EER 비교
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

from src.common.metrics import eer  # noqa: E402
from src.personalization.dtw import DTWPersonalizer  # noqa: E402
from src.preprocess import load_utterance  # noqa: E402

ALL_METHODS = ("dtw", "siamese", "siamese_nearest", "ensemble")


def load(paths, min_valid: float) -> dict[int, list]:
    out = defaultdict(list)
    for p in sorted(paths):
        u = load_utterance(p)
        if u.is_usable(min_valid) and u.label.isdigit():
            out[int(u.label)].append(u)
    return out


def challenge(pool: dict[int, list[float]], rng: random.Random, n_digits: int, n: int) -> list[float]:
    digits = [d for d in pool if pool[d]]
    return [float(np.mean([rng.choice(pool[d]) for d in rng.sample(digits, n_digits)])) for _ in range(n)]


def frr_at_far(gen: list[float], imp: list[float], far: float) -> float:
    thr = float(np.quantile(imp, 1 - far))
    return float(np.mean(np.array(gen) < thr))


def make_dtw(args):
    if args.dtw_feat == "pos":
        return DTWPersonalizer()
    from src.personalization.siamese import load_checkpoint
    _, ck = load_checkpoint(args.model)
    return DTWPersonalizer(feat="posvel", mu=ck["mu"], sd=ck["sd"])


def make(method: str, args):
    if method == "dtw":
        return make_dtw(args)
    from src.personalization.siamese import SiamesePersonalizer
    template = "nearest" if method == "siamese_nearest" else "mean"
    if method != "ensemble":
        return SiamesePersonalizer(args.model, template=template)
    from src.personalization.ensemble import EnsemblePersonalizer, load_calib
    calib, w = load_calib(args.calib)
    return EnsemblePersonalizer(make_dtw(args), SiamesePersonalizer(args.model, template=args.template), calib, w)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/processed"))
    ap.add_argument("--speaker", default="S001")
    ap.add_argument("--sessions", default="20261113_s1,20261123_s1", help="이전 날,다른 날")
    ap.add_argument("--methods", default=",".join(ALL_METHODS))
    ap.add_argument("--model", default=str(ROOT / "models/siamese_lip_all.pt"))
    ap.add_argument("--template", default="nearest", choices=["mean", "nearest"], help="앙상블 안의 샴 템플릿")
    ap.add_argument("--calib", default=str(ROOT / "results/personalization_cv/ensemble_calib.json"))
    ap.add_argument("--dtw-feat", default="pos", choices=["pos", "posvel"], help="posvel 은 --model 의 mu, sd 사용")
    ap.add_argument("--n-enroll", type=int, default=3)
    ap.add_argument("--seq-len", type=int, default=3)
    ap.add_argument("--n-seq", type=int, default=500)
    ap.add_argument("--far", type=float, default=0.05, help="본인 거부율을 잴 때 허용할 타인 통과율")
    ap.add_argument("--min-valid", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results/cross_session"))
    args = ap.parse_args()

    root = Path(args.data)
    s1, s2 = args.sessions.split(",")
    a = load((root / args.speaker / s1).glob("digit_*.npz"), args.min_valid)
    b = load((root / args.speaker / s2).glob("digit_*.npz"), args.min_valid)
    others = {p.name: load(p.glob("*/digit_*.npz"), args.min_valid)
              for p in sorted(root.iterdir()) if p.is_dir() and p.name != args.speaker}
    others = {s: v for s, v in others.items() if v}
    k = args.n_enroll
    digits = [d for d in range(10) if len(a[d]) > k and len(b[d]) > k]
    if len(digits) < args.seq_len or not others:
        sys.exit(f"숫자별로 두 세션 모두 {k + 1}개 이상, 타인 1명 이상이 필요합니다 (가능한 숫자 {digits}).")
    print(f"{args.speaker}: {s1} vs {s2}, 숫자 {len(digits)}개, 타인 {', '.join(others)}")

    h = (k + 1) // 2
    conds = {
        f"① {s1[4:8]}만 ({k})": lambda d: a[d][:k],
        f"② {s2[4:8]}만 ({k})": lambda d: b[d][:k],
        f"③ 섞어서 ({k})": lambda d: a[d][:h] + b[d][:k - h],
        f"④ 섞어서 ({2 * k})": lambda d: a[d][:k] + b[d][:k],
    }
    tests = {f"{s1[4:8]} 테스트": lambda d: a[d][k:], f"{s2[4:8]} 테스트": lambda d: b[d][k:]}

    rows = []
    for method in args.methods.split(","):
        if method not in ALL_METHODS:
            sys.exit(f"--methods 는 {ALL_METHODS} 중에서: {method}")
        print(f"\n[{method}]  {args.seq_len}자리 EER / 본인 평균 / 본인 거부율 (타인 통과 {args.far:.0%} 기준)")
        print(f"{'등록 조건':<14} " + " ".join(f"{t:>26}" for t in tests))
        for cname, enroll in conds.items():
            m = make(method, args)
            imp = {}
            for d in digits:
                m.enroll(f"{args.speaker}:{d}", enroll(d))
                imp[d] = [m.score(f"{args.speaker}:{d}", u).score for s in others.values() for u in s.get(d, [])]
            cells = []
            for tname, test in tests.items():
                gen = {d: [m.score(f"{args.speaker}:{d}", u).score for u in test(d)] for d in digits}
                rng = random.Random(args.seed)
                g, i = challenge(gen, rng, args.seq_len, args.n_seq), challenge(imp, rng, args.seq_len, args.n_seq)
                e = eer(g, i)[0]
                gm = float(np.mean([v for d in digits for v in gen[d]]))
                im = float(np.mean([v for d in digits for v in imp[d]]))
                fr = frr_at_far(g, i, args.far)
                rows.append({"method": method, "enroll": cname, "test": tname, "eer": e,
                             "genuine_mean": gm, "impostor_mean": im, "frr": fr})
                cells.append(f"{e:5.1%} / {gm:.3f} / {fr:4.0%}")
            print(f"{cname:<14} " + " ".join(f"{c:>26}" for c in cells))
        print(f"   (타인 평균 {im:.3f})")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{args.speaker}_{s1}_{s2}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n결과: {out / f'{args.speaker}_{s1}_{s2}.csv'}")


if __name__ == "__main__":
    main()
