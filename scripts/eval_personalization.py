# 고정 문장 개인화 EER 평가: 사람마다 본인 발화 앞 n개로 등록, 나머지 본인 vs 모방 발화로 평가
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.metrics import eer  # noqa: E402
from src.personalization.dtw import DTWPersonalizer, is_genuine, owner_of  # noqa: E402
from src.preprocess import load_utterance  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/processed"))
    ap.add_argument("--n-enroll", type=int, default=5)
    ap.add_argument("--min-valid", type=float, default=0.8)
    ap.add_argument("--band", type=float, default=0.3)
    ap.add_argument("--out", default=str(ROOT / "results/personalization"))
    ap.add_argument("--save-templates", default="")
    args = ap.parse_args()

    utts = []
    for p in sorted(Path(args.data).rglob("fixed*.npz")):
        u = load_utterance(p)
        if u.is_usable(args.min_valid):
            utts.append((p, u))
    if not utts:
        sys.exit(f"고정 문장 데이터가 없습니다: {args.data}")

    genuine, mimic = defaultdict(list), defaultdict(list)
    for p, u in sorted(utts, key=lambda x: x[1].meta.get("recorded_at", 0)):
        (genuine if is_genuine(u) else mimic)[owner_of(u)].append((p, u))

    model = DTWPersonalizer(band=args.band)
    rows = []
    for owner, items in sorted(genuine.items()):
        if len(items) <= args.n_enroll:
            print(f"[skip] {owner}: 본인 발화 {len(items)}개 (등록 {args.n_enroll}개 + 평가용이 필요)")
            continue
        model.enroll(owner, [u for _, u in items[:args.n_enroll]])
        tests = [("genuine", p, u) for p, u in items[args.n_enroll:]]
        tests += [("mimic", p, u) for p, u in mimic.get(owner, [])]
        # 다른 사람이 자기 문장을 말한 경우 (쉬운 공격, 참고용)
        tests += [("other", p, u) for o, its in genuine.items() if o != owner for p, u in its]
        for kind, p, u in tests:
            s = model.score(owner, u)
            rows.append({"owner": owner, "kind": kind, "speaker": u.speaker_id,
                         "distance": s.distance, "score": s.score, "file": str(p)})

    if not rows:
        sys.exit("평가할 수 있는 사용자가 없습니다.")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if args.save_templates:
        model.save(args.save_templates)

    def pick(owner=None, kind=None):
        return np.array([r["score"] for r in rows
                         if (owner is None or r["owner"] == owner) and (kind is None or r["kind"] == kind)])

    print(f"\n{'owner':8} {'본인':>5} {'모방':>5} {'EER(모방)':>10} {'EER(타문장)':>12}")
    for owner in sorted({r["owner"] for r in rows}):
        g, m, o = pick(owner, "genuine"), pick(owner, "mimic"), pick(owner, "other")
        print(f"{owner:8} {len(g):5d} {len(m):5d} {eer(g, m)[0]:10.1%} {eer(g, o)[0]:12.1%}")
    g, m, o = pick(kind="genuine"), pick(kind="mimic"), pick(kind="other")
    e, t = eer(g, m)
    print(f"{'전체':8} {len(g):5d} {len(m):5d} {e:10.1%} {eer(g, o)[0]:12.1%}")
    print(f"\n모방 기준 EER {e:.1%} (임계값 score={t:.3f}), 계획서 목표 ≤ 10%")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 3.5))
        bins = np.linspace(0, 1, 31)
        ax.hist(g, bins=bins, alpha=0.6, label="genuine")
        if len(m):
            ax.hist(m, bins=bins, alpha=0.6, label="mimic")
        if len(o):
            ax.hist(o, bins=bins, alpha=0.4, label="other sentence")
        if np.isfinite(t):
            ax.axvline(t, color="k", ls="--", lw=1, label=f"EER thr {t:.2f}")
        ax.set_xlabel("personalization score (DTW)")
        ax.set_ylabel("count")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "score_hist.png", dpi=150)
        print(f"그래프: {out / 'score_hist.png'}")
    except ImportError:
        print("matplotlib 이 없어 그래프는 건너뜁니다.")
    print(f"점수 CSV: {out / 'scores.csv'}")


if __name__ == "__main__":
    main()
