# 숫자 단위 개인화 EER: 숫자 1개 단위 + 랜덤 챌린지(숫자 3개) 평균 점수
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.metrics import eer  # noqa: E402
from src.personalization.data import load_digit_utts  # noqa: E402
from src.personalization.dtw import DTWPersonalizer  # noqa: E402
from src.personalization.evaluate_digits import challenge_rows, pick, score_digits, summarize  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/grid/processed"))
    ap.add_argument("--method", default="dtw", choices=["dtw", "siamese", "ensemble"])
    ap.add_argument("--model", default=str(ROOT / "models/siamese_lip.pt"))
    ap.add_argument("--template", default="mean", choices=["mean", "nearest"], help="샴 등록 템플릿")
    ap.add_argument("--calib", default=str(ROOT / "results/personalization_cv/ensemble_calib.json"),
                    help="앙상블 보정값 (cv_personalization.py 가 저장)")
    ap.add_argument("--dtw-feat", default="pos", choices=["pos", "posvel"], help="posvel 은 --model 의 mu, sd 사용")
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

    data = load_digit_utts(args.data, args.min_valid)
    split_path = Path(args.model).with_suffix(".split.json")
    split = json.loads(split_path.read_text()) if split_path.exists() else None
    if args.speakers == "test":
        if not split or not split["test"]:
            sys.exit(f"{split_path} 에 평가 화자가 없습니다. --test-ratio 0.3 으로 학습한 모델이 필요합니다.")
        data = {s: v for s, v in data.items() if s in set(split["test"])}
    elif args.method != "dtw" and split and set(data) & set(split["train"]):
        print("[주의] 학습에 쓴 화자가 평가에 섞여 있어 성능이 부풀려집니다. --speakers test 를 권장합니다.")
    if len(data) < 2:
        sys.exit(f"화자가 2명 이상 필요합니다: {args.data}")

    mu = sd = None
    if args.dtw_feat == "posvel":
        from src.personalization.siamese import load_checkpoint
        _, ck = load_checkpoint(args.model)
        mu, sd = ck["mu"], ck["sd"]
    if args.method == "dtw":
        model = DTWPersonalizer(band=args.band, feat=args.dtw_feat, mu=mu, sd=sd)
    else:
        from src.personalization.siamese import SiamesePersonalizer
        model = SiamesePersonalizer(args.model, template=args.template)
        if args.method == "ensemble":
            from src.personalization.ensemble import EnsemblePersonalizer, load_calib
            if not Path(args.calib).exists():
                sys.exit(f"{args.calib} 가 없습니다. 먼저 scripts/cv_personalization.py 를 실행하세요.")
            calib, w = load_calib(args.calib)
            model = EnsemblePersonalizer(DTWPersonalizer(band=args.band, feat=args.dtw_feat, mu=mu, sd=sd),
                                         model, calib, w)
    tests, owners, digit_rows, scores = score_digits(model, data, args.n_enroll, args.impostor_per_speaker, rng)
    if not tests:
        sys.exit(f"숫자별 발화가 {args.n_enroll + 1}개 이상인 화자가 없습니다. --per-digit 을 늘리거나 --n-enroll 을 줄이세요.")
    print(f"[{args.method}] 화자 {len(owners)}명 ({args.speakers}), 등록된 (화자, 숫자) {len(tests)}개")

    print("\n[숫자 1개 단위]")
    print("숫자  " + " ".join(f"{d:>6}" for d in range(10)))
    print("EER   " + " ".join(f"{eer(pick(digit_rows, 'genuine', digit=d), pick(digit_rows, 'impostor', digit=d))[0]:6.1%}"
                              for d in range(10)))
    e1, _ = eer(pick(digit_rows, "genuine"), pick(digit_rows, "impostor"))
    print(f"전체  {e1:.1%}  (본인 {len(pick(digit_rows, 'genuine'))}, 타인 {len(pick(digit_rows, 'impostor'))})")

    seq_lens = [int(x) for x in str(args.seq_len).split(",")]
    by_len = {n: challenge_rows(tests, owners, scores, n, args.n_seq, rng) for n in seq_lens}
    print("\n[랜덤 챌린지 길이별, 숫자별 점수 평균]")
    print(f"{'길이':>4} {'EER':>7} {'95% 구간':>17} {'화자별 평균':>9} {'최대':>7} {'임계값':>8}")
    for n, rows in by_len.items():
        r = summarize(rows, owners, args.bootstrap, rng)
        ci = f"{r['lo']:.1%} ~ {r['hi']:.1%}" if np.isfinite(r["lo"]) else "-"
        print(f"{n:>4} {r['eer']:7.1%} {ci:>17} {r['owner_mean']:9.1%} {r['owner_max']:7.1%} {r['thr']:8.3f}")
    print("계획서 목표: 개인화 EER ≤ 10%")

    tag = args.method + ("_nearest" if args.method != "dtw" and args.template == "nearest" else "")
    tag += "_posvel" if args.dtw_feat == "posvel" and args.method != "siamese" else ""
    out = Path(args.out or ROOT / f"results/personalization_digits/{tag}_{args.speakers}")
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
