# 입술 개인화 v2 학습: 같은 숫자를 말한 발화끼리 같은 사람은 가깝게, 다른 사람은 멀게 (batch-hard triplet)
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.personalization.data import load_digit_utts, split_speakers  # noqa: E402
from src.personalization.siamese import save_checkpoint  # noqa: E402
from src.personalization.train import train_encoder  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/grid/processed"))
    ap.add_argument("--out", default=str(ROOT / "models/siamese_lip.pt"))
    ap.add_argument("--test-ratio", type=float, default=0.3, help="0 이면 전원 학습 (한국어 등 다른 데이터에 쓸 최종 모델)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--speakers-per-batch", type=int, default=8)
    ap.add_argument("--utts-per-speaker", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--emb", type=int, default=64)
    ap.add_argument("--geo-aug", action="store_true", help="입 벌림, 입 폭, 기울기 증강 (다른 날 변화 대비)")
    ap.add_argument("--min-valid", type=float, default=0.8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    data = load_digit_utts(args.data, args.min_valid)
    split = split_speakers(list(data), args.test_ratio, args.seed)
    if len(split["train"]) < args.speakers_per_batch:
        sys.exit(f"학습 화자 {len(split['train'])}명 < --speakers-per-batch {args.speakers_per_batch}")
    print(f"학습 화자 {len(split['train'])}명, 평가 화자 {len(split['test'])}명 (평가 화자는 학습에 쓰지 않음)")
    print(f"평가 화자: {', '.join(split['test']) or '없음 (전원 학습)'}")

    try:
        model, mu, sd, cfg = train_encoder(
            data, split["train"], steps=args.steps, speakers_per_batch=args.speakers_per_batch,
            utts_per_speaker=args.utts_per_speaker, lr=args.lr, margin=args.margin, hidden=args.hidden,
            emb=args.emb, device=args.device, seed=args.seed, log=lambda m: print(m, flush=True), geo_aug=args.geo_aug)
    except ValueError as e:
        sys.exit(str(e))

    save_checkpoint(args.out, model, mu, sd, cfg, split, {"geo_aug": args.geo_aug})
    Path(args.out).with_suffix(".split.json").write_text(json.dumps(split, indent=2))
    print(f"\n저장: {args.out}")
    print("평가: python scripts/eval_personalization_digits.py --method siamese "
          "--speakers test --seq-len 1,2,3,4,5")
    print("비교: python scripts/eval_personalization_digits.py --method dtw "
          "--speakers test --seq-len 1,2,3,4,5")
    print("교차 검증: python scripts/cv_personalization.py")


if __name__ == "__main__":
    main()
