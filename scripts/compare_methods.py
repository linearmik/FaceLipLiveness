# 저장된 교차 검증 점수로 DTW 와 샴의 EER 차이와 95% 구간 계산 (다시 학습하지 않음)
from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.personalization.evaluate_digits import paired_bootstrap_diff  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results/personalization_cv"))
    ap.add_argument("--a", default="dtw")
    ap.add_argument("--b", default="siamese")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    path = Path(args.results) / "challenge_scores.csv"
    if not path.exists():
        sys.exit(f"{path} 가 없습니다. 먼저 scripts/cv_personalization.py 를 실행하세요.")
    rows = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["score"] = float(r["score"])
            rows[(r["method"], int(r["seq_len"]))].append(r)
    owners = sorted({r["owner"] for rs in rows.values() for r in rs})
    lens = sorted({n for _, n in rows})
    rng = random.Random(args.seed)

    print(f"[EER 차이 = {args.a} - {args.b}, 화자 {len(owners)}명, 화자 단위 짝지은 부트스트랩 {args.bootstrap}회]")
    print(f"{'길이':>4} {'차이':>8} {'95% 구간':>20} {'개선이 아닐 확률':>16}")
    out = []
    for n in lens:
        r = paired_bootstrap_diff(rows[(args.a, n)], rows[(args.b, n)], owners, args.bootstrap, rng)
        out.append({"seq_len": n, **r})
        print(f"{n:>4} {r['diff'] * 100:+7.1f}%p {r['lo'] * 100:+7.1f} ~ {r['hi'] * 100:+5.1f}%p {r['p_not_better']:16.3f}")
    print(f"\n95% 구간이 0보다 크면 {args.b} 가 {args.a} 보다 확실히 낮은 EER (개선이 우연이 아님)")
    with open(Path(args.results) / "method_diff.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"저장: {Path(args.results) / 'method_diff.csv'}")


if __name__ == "__main__":
    main()
