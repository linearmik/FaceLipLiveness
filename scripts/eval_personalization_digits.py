# 숫자 단위 개인화 EER: 숫자 1개 단위 + 랜덤 챌린지(숫자 3개) 평균 점수
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.challenge import pick_digits  # noqa: E402
from src.common.metrics import eer  # noqa: E402
from src.personalization.data import load_digit_utts  # noqa: E402
from src.personalization.dtw import DTWPersonalizer  # noqa: E402


def bootstrap_eer(seq_rows: list[dict], owners: list[str], n: int, rng: random.Random) -> tuple[float, float]:
    # 화자 단위로 다시 뽑아 EER 의 95% 구간 추정
    by_owner = defaultdict(lambda: ([], []))
    for r in seq_rows:
        by_owner[r["owner"]][0 if r["kind"] == "genuine" else 1].append(r["score"])
    vals = []
    for _ in range(n):
        g, i = [], []
        for o in rng.choices(owners, k=len(owners)):
            g += by_owner[o][0]
            i += by_owner[o][1]
        vals.append(eer(g, i)[0])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/grid/processed"))
    ap.add_argument("--method", default="dtw", choices=["dtw", "siamese"])
    ap.add_argument("--model", default=str(ROOT / "models/siamese_lip.pt"))
    ap.add_argument("--speakers", default="all", choices=["all", "test"],
                    help="test: 샴 학습에 쓰지 않은 평가 화자만 (DTW 와 공정 비교용)")
    ap.add_argument("--n-enroll", type=int, default=3)
    ap.add_argument("--impostor-per-speaker", type=int, default=3, help="타인 1명당 숫자별 비교 개수")
    ap.add_argument("--seq-len", default="3", help="예: 3 또는 1,2,3,4,5")
    ap.add_argument("--n-seq", type=int, default=100, help="화자당 모의 챌린지 수 (본인, 타인 각각)")
    ap.add_argument("--min-valid", type=float, default=0.8)
    ap.add_argument("--band", type=float, default=0.3)
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="기본값: results/personalization_digits/<method>_<speakers>")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    if args.n_enroll < 2:
        sys.exit("--n-enroll 은 2 이상이어야 합니다.")

    if args.method == "siamese" and args.speakers != "test":
        print("[주의] 학습에 쓴 화자까지 평가하면 성능이 부풀려집니다. --speakers test 를 권장합니다.")
    data = load_digit_utts(args.data, args.min_valid)
    if args.speakers == "test":
        split_path = Path(args.model).with_suffix(".split.json")
        if not split_path.exists():
            sys.exit(f"{split_path} 가 없습니다. 먼저 scripts/train_siamese.py 를 실행하세요.")
        test = set(json.loads(split_path.read_text())["test"])
        data = {s: v for s, v in data.items() if s in test}
    if len(data) < 2:
        sys.exit(f"화자가 2명 이상 필요합니다: {args.data}")

    if args.method == "siamese":
        from src.personalization.siamese import SiamesePersonalizer
        model = SiamesePersonalizer(args.model)
    else:
        model = DTWPersonalizer(band=args.band)
    tests: dict[tuple[str, int], list] = {}
    for spk, digits in data.items():
        for d, utts in digits.items():
            if len(utts) > args.n_enroll:
                model.enroll(f"{spk}:{d}", utts[:args.n_enroll])
                tests[(spk, d)] = utts[args.n_enroll:]
    owners = sorted({spk for spk, _ in tests})
    if not tests:
        sys.exit(f"숫자별 발화가 {args.n_enroll + 1}개 이상인 화자가 없습니다. --per-digit 을 늘리거나 --n-enroll 을 줄이세요.")
    print(f"[{args.method}] 화자 {len(owners)}명 ({args.speakers}), 등록된 (화자, 숫자) {len(tests)}개")

    digit_rows = []
    scores: dict[tuple, list[float]] = defaultdict(list)  # (owner, digit, attacker) -> scores
    for (owner, d), utts in sorted(tests.items()):
        key = f"{owner}:{d}"
        cands = [("genuine", owner, u) for u in utts]
        for other, digits in data.items():
            if other != owner and d in digits:
                pool = digits[d]
                cands += [("impostor", other, u)
                          for u in rng.sample(pool, min(args.impostor_per_speaker, len(pool)))]
        for kind, attacker, u in cands:
            s = model.score(key, u).score
            digit_rows.append({"owner": owner, "digit": d, "kind": kind, "speaker": attacker, "score": s})
            scores[(owner, d, attacker)].append(s)
        if d == max(dd for (o, dd) in tests if o == owner):
            print(f"  채점 완료 {owner}")

    def challenge_rows(n_digits: int) -> list[dict]:
        rows = []
        for owner in owners:
            have = {d for (o, d) in tests if o == owner}
            others = [o for o in owners if o != owner]
            for _ in range(args.n_seq):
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

    def pick(rows, kind, **f):
        return [r["score"] for r in rows if r["kind"] == kind and all(r[k] == v for k, v in f.items())]

    print("\n[숫자 1개 단위]")
    print("숫자  " + " ".join(f"{d:>6}" for d in range(10)))
    print("EER   " + " ".join(f"{eer(pick(digit_rows, 'genuine', digit=d), pick(digit_rows, 'impostor', digit=d))[0]:6.1%}"
                              for d in range(10)))
    e1, _ = eer(pick(digit_rows, "genuine"), pick(digit_rows, "impostor"))
    print(f"전체  {e1:.1%}  (본인 {len(pick(digit_rows, 'genuine'))}, 타인 {len(pick(digit_rows, 'impostor'))})")

    seq_lens = [int(x) for x in str(args.seq_len).split(",")]
    by_len: dict[int, list[dict]] = {n: challenge_rows(n) for n in seq_lens}
    print("\n[랜덤 챌린지 길이별, 숫자별 점수 평균]")
    print(f"{'길이':>4} {'EER':>7} {'95% 구간':>17} {'화자별 평균':>9} {'최대':>7} {'임계값':>8}")
    for n, rows in by_len.items():
        e, t = eer(pick(rows, "genuine"), pick(rows, "impostor"))
        ci = "-"
        if args.bootstrap and len(owners) >= 3:
            lo, hi = bootstrap_eer(rows, owners, args.bootstrap, rng)
            ci = f"{lo:.1%} ~ {hi:.1%}"
        po = [x for x in (eer(pick(rows, "genuine", owner=o), pick(rows, "impostor", owner=o))[0] for o in owners)
              if np.isfinite(x)]
        print(f"{n:>4} {e:7.1%} {ci:>17} {np.mean(po):9.1%} {max(po):7.1%} {t:8.3f}")
    print("계획서 목표: 개인화 EER ≤ 10%")

    out = Path(args.out or ROOT / f"results/personalization_digits/{args.method}_{args.speakers}")
    out.mkdir(parents=True, exist_ok=True)
    all_rows = [r for rows in by_len.values() for r in rows]
    for name, rows in (("digit_scores.csv", digit_rows), ("challenge_scores.csv", all_rows)):
        if rows:
            with open(out / name, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        main_len = 3 if 3 in by_len else seq_lens[0]
        fig, axes = plt.subplots(1, 3 if len(seq_lens) > 1 else 2, figsize=(15 if len(seq_lens) > 1 else 10, 3.5))
        bins = np.linspace(0, 1, 41)
        for ax, (gg, ii, title) in zip(axes, [
            (pick(digit_rows, "genuine"), pick(digit_rows, "impostor"), "single digit"),
            (pick(by_len[main_len], "genuine"), pick(by_len[main_len], "impostor"), f"random challenge ({main_len} digits)"),
        ]):
            if gg:
                ax.hist(gg, bins=bins, alpha=0.6, density=True, label="genuine")
            if ii:
                ax.hist(ii, bins=bins, alpha=0.6, density=True, label="impostor (same digit)")
            ax.set_title(title)
            ax.set_xlabel(f"personalization score ({args.method})")
            ax.legend()
        if len(seq_lens) > 1:
            ees = [eer(pick(by_len[n], "genuine"), pick(by_len[n], "impostor"))[0] * 100 for n in seq_lens]
            axes[2].plot(seq_lens, ees, marker="o")
            axes[2].axhline(10, color="k", ls="--", lw=1, label="target 10%")
            axes[2].set_xlabel("challenge length (digits)")
            axes[2].set_ylabel("EER (%)")
            axes[2].set_xticks(seq_lens)
            axes[2].set_title("EER vs challenge length")
            axes[2].legend()
        fig.tight_layout()
        fig.savefig(out / "score_hist.png", dpi=150)
    except ImportError:
        pass
    print(f"\n결과: {out}")

if __name__ == "__main__":
    main()
