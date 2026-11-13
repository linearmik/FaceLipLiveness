# 고정 문장 개인화 EER 평가 진입점 (로직은 src/personalization/evaluate.py)
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config  # noqa: E402
from src.personalization.dtw import DTWPersonalizer  # noqa: E402
from src.personalization.evaluate import (  # noqa: E402
    load_fixed_utterances, pick_scores, run_evaluation, summarize)


def main() -> None:
    cfg = load_config("personalization")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/processed"))
    ap.add_argument("--n-enroll", type=int, default=cfg["evaluate"]["n_enroll"])
    ap.add_argument("--min-valid", type=float, default=cfg["evaluate"]["min_valid"])
    ap.add_argument("--band", type=float, default=cfg["dtw"]["band"])
    ap.add_argument("--out", default=str(ROOT / "results/personalization"))
    ap.add_argument("--save-templates", default="")
    args = ap.parse_args()

    utts = load_fixed_utterances(args.data, args.min_valid)
    if not utts:
        sys.exit(f"고정 문장 데이터가 없습니다: {args.data}")

    model = DTWPersonalizer(band=args.band)
    rows = run_evaluation(model, utts, args.n_enroll)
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

    summary = summarize(rows)
    print(f"\n{'owner':8} {'본인':>5} {'모방':>5} {'EER(모방)':>10} {'EER(타문장)':>12}")
    for owner, s in summary["per_owner"].items():
        print(f"{owner:8} {s['n_genuine']:5d} {s['n_mimic']:5d} {s['eer_mimic']:10.1%} {s['eer_other']:12.1%}")
    t = summary["threshold"]
    print(f"{'전체':8} {summary['n_genuine']:5d} {summary['n_mimic']:5d} "
          f"{summary['eer_mimic']:10.1%} {summary['eer_other']:12.1%}")
    print(f"\n모방 기준 EER {summary['eer_mimic']:.1%} (임계값 score={t:.3f}), 계획서 목표 ≤ 10%")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        g, m, o = (pick_scores(rows, kind=k) for k in ("genuine", "mimic", "other"))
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
