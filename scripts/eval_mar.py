# MAR 폴백(src/lipreading/mar.py) 임계값 조정: 실제 발화 구간 vs 정지 영상(사진 공격 흉내) 구간의 통과율
# 실제 구간: word / digit / challenge 발화의 prompt_onsets_sec 마다 [onset + delay, + duration]
# 구간마다 기대하는 입 열림 횟수는 화면에 띄운 글자(prompt_texts)의 음절 수 (없으면 1음절)
# 정지 구간: 같은 발화의 입술 랜드마크를 첫 프레임으로 고정하고 작은 떨림만 더한 것
# 사용: python scripts/eval_mar.py --data data/processed
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.challenge.viseme import syllables  # noqa: E402
from src.common.config import load_config  # noqa: E402
from src.data import build_index  # noqa: E402
from src.lipreading.mar import DEFAULT_MAR, check_segments, mar_series  # noqa: E402
from src.lipreading.predict import predict_delay  # noqa: E402


def segments(utt, delay: float) -> tuple[list[tuple[int, int]], list[int]]:
    # (구간 프레임 목록, 구간별 음절 수)
    onsets = utt.meta.get("prompt_onsets_sec") or []
    durs = utt.meta.get("prompt_durations_sec") or []
    texts = utt.meta.get("prompt_texts") or [""] * len(onsets)
    out, syl = [], []
    for s, d, text in zip(onsets, durs, texts):
        a, b = int((s + delay) * utt.fps), int((s + delay + d) * utt.fps)
        if b - a >= 3:
            out.append((max(0, a), min(utt.num_frames, b)))
            syl.append(max(1, syllables(text)))
    return out, syl


def main() -> None:
    cfg = load_config("lipreading")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/processed"))
    ap.add_argument("--delay", type=float, default=predict_delay(cfg),
                    help="표시 후 반응 지연(초). 기본값은 인증 때 MAR 폴백과 같은 predict.delay_sec")
    ap.add_argument("--jitter", type=float, default=0.005, help="정지 영상에 더할 랜드마크 떨림 (정규화 좌표)")
    ap.add_argument("--out", default=str(ROOT / "results/lipreading_word/eval_mar.json"))
    args = ap.parse_args()

    from src.preprocess.io import load_utterance

    rng = np.random.default_rng(0)
    mcfg = {**DEFAULT_MAR, **cfg.get("mar", {})}
    live, static = [], []
    for r in build_index(args.data):
        if r.utt_type not in ("word", "digit", "challenge"):
            continue
        utt = load_utterance(r.path)
        if not utt.is_usable(0.8):
            continue
        frozen = np.repeat(utt.lip_lm[utt.valid.argmax()][None], utt.num_frames, 0)
        frozen = frozen + rng.normal(0, args.jitter, frozen.shape).astype(np.float32)
        m_live, m_static = mar_series(utt.lip_lm, utt.valid), mar_series(frozen)
        spans, syl = segments(utt, args.delay)
        live += check_segments(m_live, spans, mcfg, syl)
        static += check_segments(m_static, spans, mcfg, syl)
    if not live:
        sys.exit(f"prompt_onsets_sec 가 있는 word/digit/challenge 발화가 없습니다: {args.data}")

    res = {
        "cfg": mcfg, "n_segments": len(live),
        "live_pass": float(np.mean([s.passed for s in live])),
        "static_pass": float(np.mean([s.passed for s in static])),
        "live_peaks": {int(k): int(v) for k, v in zip(*np.unique([s.peaks for s in live], return_counts=True))},
        "live_range_pct": {p: float(np.percentile([s.range for s in live], p)) for p in (5, 10, 25, 50)},
        "static_range_max": float(max(s.range for s in static)),
    }
    print(f"구간 {res['n_segments']}개 | 실제 발화 통과 {res['live_pass']:.1%} | 정지 영상 통과 {res['static_pass']:.1%}")
    print("실제 발화 입 열림 횟수 분포:", res["live_peaks"])
    print("실제 발화 MAR 변화폭 백분위:", {k: round(v, 3) for k, v in res["live_range_pct"].items()},
          "| 정지 영상 최대:", round(res["static_range_max"], 3))
    print("min_range 는 정지 영상 최대보다 크고 실제 발화 5~10 백분위보다 작게 두면 된다.")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"결과 저장: {out}")


if __name__ == "__main__":
    main()
