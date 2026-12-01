# 입술 개인화 k-fold 교차 검증: 화자를 k 묶음으로 나눠 샴을 k 번 학습, 모든 화자를 "처음 보는 사람"으로 DTW vs 샴 vs 앙상블 비교
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.metrics import eer  # noqa: E402
from src.personalization.data import kfold_splits, load_digit_utts  # noqa: E402
from src.personalization.dtw import DTWPersonalizer  # noqa: E402
from src.personalization.ensemble import calibrate, fuse_rows, save_calib  # noqa: E402
from src.personalization.evaluate_digits import challenge_rows, pick, score_digits, summarize  # noqa: E402
from src.personalization.siamese import SiamesePersonalizer, save_checkpoint  # noqa: E402
from src.personalization.train import train_encoder  # noqa: E402

METHODS = ("dtw", "siamese", "ensemble")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/grid/processed"))
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seq-len", default="1,2,3,4,5")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--n-enroll", type=int, default=3)
    ap.add_argument("--impostor-per-speaker", type=int, default=3)
    ap.add_argument("--n-seq", type=int, default=100)
    ap.add_argument("--min-valid", type=float, default=0.8)
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--models", default=str(ROOT / "models/cv"))
    ap.add_argument("--out", default=str(ROOT / "results/personalization_cv"))
    ap.add_argument("--geo-aug", action="store_true", help="입 벌림, 입 폭, 기울기 증강 (다른 날 변화 대비)")
    ap.add_argument("--template", default="mean", choices=["mean", "nearest"])
    ap.add_argument("--dtw-feat", default="pos", choices=["pos", "posvel"],
                    help="posvel: 좌표 + 변화량, fold 학습 화자 기준 표준화")
    ap.add_argument("--ensemble-weight", type=float, default=0.5, help="앙상블에서 DTW 비중")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    data = load_digit_utts(args.data, args.min_valid)
    splits = kfold_splits(list(data), args.folds, args.seed)
    seq_lens = [int(x) for x in args.seq_len.split(",")]
    print(f"화자 {len(data)}명, {args.folds}-fold 교차 검증 (학습 화자와 평가 화자는 fold 마다 겹치지 않음)")

    digit_rows = {m: [] for m in METHODS}
    seq_rows = {m: {n: [] for n in seq_lens} for m in METHODS}
    fold_eer = {m: [] for m in METHODS}
    models_dir = Path(args.models)
    folds = []
    for i, split in enumerate(splits, 1):
        print(f"\n=== fold {i}/{args.folds}: 학습 {len(split['train'])}명, 평가 {len(split['test'])}명 "
              f"({', '.join(split['test'])})", flush=True)
        model, mu, sd, cfg = train_encoder(data, split["train"], steps=args.steps, device=args.device,
                                           seed=args.seed + i, log=lambda m: print("  " + m, flush=True),
                                           geo_aug=args.geo_aug)
        ckpt = models_dir / f"siamese_fold{i}.pt"
        save_checkpoint(ckpt, model, mu, sd, cfg, split, {"geo_aug": args.geo_aug})

        test_data = {s: data[s] for s in split["test"]}
        fold = {}
        for method in ("dtw", "siamese"):
            scorer = (SiamesePersonalizer(ckpt, template=args.template) if method == "siamese"
                      else DTWPersonalizer(feat=args.dtw_feat, mu=mu, sd=sd))
            rng = random.Random(args.seed * 1000 + i)  # 세 방법이 같은 타인 표본, 같은 챌린지로 평가되게 같은 시드
            tests, owners, rows, _ = score_digits(scorer, test_data, args.n_enroll,
                                                  args.impostor_per_speaker, rng, log=None)
            fold[method] = (rows, rng.getstate())
            print(f"  {method:8s} 채점 완료", flush=True)
        folds.append((i, tests, owners, fold))

    for i, tests, owners, fold in folds:
        # 앙상블 보정값은 이 fold 가 아닌 다른 fold 점수로만 계산 (평가 화자 정보가 새지 않게)
        others = [f for j, _, _, f in folds if j != i]
        calib = {m: calibrate([r for f in others for r in f[m][0]]) for m in ("dtw", "siamese")}
        fold["ensemble"] = (fuse_rows(fold["dtw"][0], fold["siamese"][0], calib, args.ensemble_weight),
                            fold["dtw"][1])
        for method in METHODS:
            rows, state = fold[method]
            for r in rows:
                r.update(method=method, fold=i)
            digit_rows[method] += rows
            scores = defaultdict(list)
            for r in rows:
                scores[(r["owner"], r["digit"], r["speaker"])].append(r["score"])
            rng = random.Random()
            rng.setstate(state)
            for n in seq_lens:
                cr = challenge_rows(tests, owners, scores, n, args.n_seq, rng)
                for r in cr:
                    r.update(method=method, fold=i)
                seq_rows[method][n] += cr
            f3 = [r for r in seq_rows[method][3 if 3 in seq_lens else seq_lens[0]] if r["fold"] == i]
            fold_eer[method].append(eer(pick(f3, "genuine"), pick(f3, "impostor"))[0])

    owners = sorted(data)
    rng = random.Random(args.seed)
    print(f"\n[숫자 1개 단위, 화자 {len(owners)}명 전원]")
    for m in METHODS:
        e, _ = eer(pick(digit_rows[m], "genuine"), pick(digit_rows[m], "impostor"))
        print(f"  {m:8s} EER {e:.1%}")

    main_len = 3 if 3 in seq_lens else seq_lens[0]
    print(f"\n[랜덤 챌린지 길이별 EER, 화자 {len(owners)}명 전원]")
    print(f"{'길이':>4}   {'DTW':>7} {'95% 구간':>15}   {'샴':>7} {'95% 구간':>15}   {'앙상블':>7} {'95% 구간':>15}")
    summary = []
    for n in seq_lens:
        cells = []
        for m in METHODS:
            r = summarize(seq_rows[m][n], owners, args.bootstrap, rng)
            summary.append({"method": m, "seq_len": n, **r})
            cells.append(f"{r['eer']:7.1%} {r['lo']:6.1%} ~ {r['hi']:5.1%}")
        print(f"{n:>4}   " + "   ".join(cells))
    print(f"\n[fold 별 {main_len}자리 EER] (값이 비슷하면 결과가 안정적)")
    for m in METHODS:
        print(f"  {m:8s} " + "  ".join(f"fold{i + 1} {e:.1%}" for i, e in enumerate(fold_eer[m])))
    print("계획서 목표: 개인화 EER ≤ 10%")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "splits.json").write_text(json.dumps(splits, indent=2))
    # 한국어 등 다른 데이터에 앙상블을 쓸 때의 보정값 (전체 fold 점수)
    save_calib(out / "ensemble_calib.json", {m: calibrate(digit_rows[m]) for m in ("dtw", "siamese")},
               args.ensemble_weight)
    (out / "config.json").write_text(json.dumps({"geo_aug": args.geo_aug, "template": args.template,
                                                 "dtw_feat": args.dtw_feat,
                                                 "ensemble_weight": args.ensemble_weight}, indent=2))
    for name, rows in (("summary.csv", summary),
                       ("digit_scores.csv", [r for m in METHODS for r in digit_rows[m]]),
                       ("challenge_scores.csv", [r for m in METHODS for n in seq_lens for r in seq_rows[m][n]])):
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        for m, label in (("dtw", "DTW (v1)"), ("siamese", "Siamese (v2)"), ("ensemble", "DTW + Siamese")):
            rs = [r for r in summary if r["method"] == m]
            y = np.array([r["eer"] for r in rs]) * 100
            err = np.array([[r["eer"] - r["lo"], r["hi"] - r["eer"]] for r in rs]).T * 100
            ax.errorbar(seq_lens, y, yerr=err, marker="o", capsize=4, label=label)
        ax.axhline(10, color="k", ls="--", lw=1, label="target 10%")
        ax.set_xlabel("challenge length (digits)")
        ax.set_ylabel("EER (%)")
        ax.set_xticks(seq_lens)
        ax.set_title(f"Lip personalization, {args.folds}-fold CV ({len(owners)} speakers)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "eer_vs_length.png", dpi=150)
    except ImportError:
        pass
    print(f"\n결과: {out}")


if __name__ == "__main__":
    main()
