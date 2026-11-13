# 입술 개인화 v2 학습: 같은 숫자를 말한 발화끼리 같은 사람은 가깝게, 다른 사람은 멀게 (batch-hard triplet)
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.personalization.data import load_digit_utts, split_speakers  # noqa: E402
from src.personalization.siamese import LipEncoder, collate, save_checkpoint, seq_features  # noqa: E402


def augment(x: np.ndarray, rng: np.random.Generator, sd: np.ndarray) -> np.ndarray:
    T = len(x)
    if T > 6:
        a, b = rng.integers(0, 3), rng.integers(0, 3)
        x = x[a:T - b]
    f = rng.uniform(0.8, 1.25)  # 말하는 속도 변화
    n = max(3, int(round(len(x) * f)))
    src = np.linspace(0, len(x) - 1, n)
    x = np.stack([np.interp(src, np.arange(len(x)), x[:, j]) for j in range(x.shape[1])], axis=1)
    return (x + rng.normal(0, 0.05, x.shape) * sd).astype(np.float32)


def batch_hard_triplet(emb: torch.Tensor, labels: torch.Tensor, margin: float) -> torch.Tensor:
    dist = 1.0 - emb @ emb.T
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    pos = dist.masked_fill(~same | eye, -1.0).max(1).values
    neg = dist.masked_fill(same, 9.0).min(1).values
    return torch.relu(pos - neg + margin).mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/grid/processed"))
    ap.add_argument("--out", default=str(ROOT / "models/siamese_lip.pt"))
    ap.add_argument("--test-ratio", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--speakers-per-batch", type=int, default=8)
    ap.add_argument("--utts-per-speaker", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--emb", type=int, default=64)
    ap.add_argument("--min-valid", type=float, default=0.8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    data = load_digit_utts(args.data, args.min_valid)
    split = split_speakers(list(data), args.test_ratio, args.seed)
    if len(split["train"]) < args.speakers_per_batch:
        sys.exit(f"학습 화자 {len(split['train'])}명 < --speakers-per-batch {args.speakers_per_batch}")
    print(f"학습 화자 {len(split['train'])}명, 평가 화자 {len(split['test'])}명 (평가 화자는 학습에 쓰지 않음)")
    print(f"평가 화자: {', '.join(split['test'])}")

    feats = {s: {d: [seq_features(u) for u in us] for d, us in data[s].items()} for s in split["train"]}
    frames = np.concatenate([f for s in feats.values() for fs in s.values() for f in fs])
    mu, sd = frames.mean(0), frames.std(0) + 1e-6

    P, K = args.speakers_per_batch, args.utts_per_speaker
    usable = {d: [s for s in feats if len(feats[s].get(d, [])) >= K] for d in range(10)}
    digits = [d for d, ss in usable.items() if len(ss) >= P]
    if not digits:
        sys.exit("배치를 만들 수 있는 숫자가 없습니다. --utts-per-speaker 나 --speakers-per-batch 를 줄이세요.")

    cfg = {"in_dim": frames.shape[1], "hidden": args.hidden, "emb": args.emb}
    model = LipEncoder(**cfg).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)

    tic, running = time.time(), 0.0
    for step in range(1, args.steps + 1):
        d = rng.choice(digits)
        spks = rng.choice(usable[d], P, replace=False)
        seqs, labels = [], []
        for i, s in enumerate(spks):
            for j in rng.choice(len(feats[s][d]), K, replace=False):
                seqs.append(augment(feats[s][d][j], rng, sd))
                labels.append(i)
        x, mask = collate(seqs, mu, sd)
        model.train()
        emb = model(x.to(args.device), mask.to(args.device))
        loss = batch_hard_triplet(emb, torch.tensor(labels, device=args.device), args.margin)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        running += loss.item()
        if step % 200 == 0:
            print(f"step {step:5d}  loss {running / 200:.4f}  {time.time() - tic:.0f}s", flush=True)
            running = 0.0

    save_checkpoint(args.out, model.cpu(), mu, sd, cfg, split)
    Path(args.out).with_suffix(".split.json").write_text(json.dumps(split, indent=2))
    print(f"\n저장: {args.out}")
    print("평가: python scripts/eval_personalization_digits.py --method siamese "
          "--speakers test --seq-len 1,2,3,4,5")
    print("비교: python scripts/eval_personalization_digits.py --method dtw "
          "--speakers test --seq-len 1,2,3,4,5")


if __name__ == "__main__":
    main()
