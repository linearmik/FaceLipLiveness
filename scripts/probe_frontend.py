# OLKAVS 프런트엔드 특징이 단어(+ 그 외) 구분에 쓸 만한지 확인 (로직은 src/lipreading/probe.py, inputs.py)
# 사용: python scripts/probe_frontend.py --data data/processed --sizes 96 224
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.challenge.vocab import load_vocab  # noqa: E402
from src.common.config import load_config  # noqa: E402
from src.data import build_index  # noqa: E402
from src.lipreading.frontend import load_olkavs_frontend  # noqa: E402
from src.lipreading.dataset import record_label  # noqa: E402
from src.lipreading.inputs import extract_clip, to_olkavs_tensor  # noqa: E402
from src.lipreading.probe import clip_embedding, evaluate  # noqa: E402


def main() -> None:
    cfg = load_config("lipreading")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/processed"))
    ap.add_argument("--weights", default=str(ROOT / cfg["pretrained"]["path"]))
    ap.add_argument("--sizes", type=int, nargs="+", default=[96, 224])
    ap.add_argument("--min-valid", type=float, default=0.8)
    ap.add_argument("--out", default=str(ROOT / "results/probe_frontend"))
    args = ap.parse_args()

    from src.preprocess.io import load_utterance  # mediapipe 가 있는 환경에서만 import 되므로 늦게 불러온다

    if not Path(args.weights).exists():
        sys.exit(f"가중치가 없습니다: {args.weights}")
    n_words = len(load_vocab()[0])
    other_digits = cfg["train"].get("digits_as_other", False)
    records = [r for r in build_index(args.data) if record_label(r, n_words, other_digits) is not None]
    if not records:
        sys.exit(f"단어 발화(word_<번호>_r<회차>.npz, word_other_r<회차>.npz)가 없습니다: {args.data}")

    clips, labels, speakers, repeats, skipped = [], [], [], [], 0
    for r in records:
        utt = load_utterance(r.path)
        if not utt.is_usable(args.min_valid):
            skipped += 1
            continue
        clips.append(extract_clip(utt, cfg["clip_frames"], int(round(cfg.get("delay_sec", 0.0) * utt.fps))))  # 학습/인증과 같은 위치
        labels.append(record_label(r, n_words, other_digits))
        speakers.append(r.speaker_id)
        repeats.append(r.repeat)
    y, speakers, repeats = np.array(labels), np.array(speakers), np.array(repeats)

    # 화자가 2명 이상이면 화자 단위로, 1명이면 회차 단위로 나눈다 (후자는 본인 발화 사이의 일반화만 본다)
    by_speaker = len(set(speakers.tolist())) >= 2
    groups = speakers if by_speaker else repeats
    print(f"클립 {len(y)}개 (얼굴 추적 실패로 제외 {skipped}개), 화자 {len(set(speakers.tolist()))}명, "
          f"분할 기준: {'화자' if by_speaker else '회차 (화자 1명이라 화자 독립 평가가 아님)'}")
    print(f"클래스별 개수 (단어 0~{n_words - 1}, {n_words} 그 외):", {int(c): int((y == c).sum()) for c in sorted(set(y.tolist()))})

    model = load_olkavs_frontend(args.weights)
    results = {}
    for size in args.sizes:
        feats = np.stack([clip_embedding(model, to_olkavs_tensor(c, size)) for c in clips])
        res = evaluate(feats, y, groups, n_words + 1)
        res["split_by"] = "speaker" if by_speaker else "repeat"
        results[str(size)] = res
        print(f"\n[{size}x{size}] 우연 {res['chance']:.0%} | 센트로이드 {res['centroid_acc']:.1%} | "
              f"선형 {res['linear_acc']:.1%}")
        print("  클래스별(선형):", {d: f"{a:.0%}" for d, a in res["linear_per_class"].items()})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n결과 저장: {out / 'probe.json'}")


if __name__ == "__main__":
    main()
