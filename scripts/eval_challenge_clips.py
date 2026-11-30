# 실제 챌린지 영상(숫자 3개 이어 말하기) 평가: 숫자 1개 영상으로 등록 -> 챌린지 영상을 숫자 구간으로 잘라 채점
# 비교 기준: 같은 숫자 조합을 "숫자 1개 영상"으로 채점한 점수 (자르기 때문에 손해가 있는지 확인)
from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.auth import split_challenge  # noqa: E402
from src.common.metrics import eer  # noqa: E402
from src.personalization import load_default_personalizer  # noqa: E402
from src.preprocess import load_utterance  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/processed"))
    ap.add_argument("--methods", default="dtw,siamese,ensemble", help="configs/personalization.yaml 설정으로 생성")
    ap.add_argument("--delays", default="0.2,0.3,0.4,0.5", help="숫자 표시 후 반응 지연(초) 후보")
    ap.add_argument("--n-enroll", type=int, default=3, help="숫자당 등록 발화 수 (나머지는 비교 기준으로 씀)")
    ap.add_argument("--n-impostor", type=int, default=5, help="챌린지 1개당 타인 1명의 숫자 영상 조합 수")
    ap.add_argument("--tail-sec", type=float, default=1.0)
    ap.add_argument("--min-valid", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    digits: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    clips: dict[str, list] = defaultdict(list)
    for p in sorted(Path(args.data).rglob("*.npz")):
        if not p.name.startswith(("digit_", "challenge_")):
            continue
        u = load_utterance(p)
        if not u.is_usable(args.min_valid):
            continue
        if u.utt_type == "digit" and u.label.isdigit():
            digits[u.speaker_id][int(u.label)].append(u)
        elif u.utt_type == "challenge" and u.meta.get("prompt_onsets_sec"):
            clips[u.speaker_id].append(u)
    k = args.n_enroll
    speakers = [s for s in sorted(digits) if all(len(digits[s][d]) >= 2 for d in range(10))]
    owners = [s for s in speakers if clips[s]]
    if not owners or len(speakers) < 2:
        sys.exit("챌린지 영상이 있는 화자 1명 이상, 숫자 영상이 있는 화자 2명 이상이 필요합니다.")
    print("챌린지 영상: " + ", ".join(f"{s} {len(clips[s])}개" for s in owners))
    print(f"타인: {', '.join(s for s in speakers if s not in owners) or '-'} 는 숫자 영상을 이어 붙인 점수로 대신함")

    delays = [float(x) for x in args.delays.split(",")]
    for method in args.methods.split(","):
        model = load_default_personalizer(method)
        for s in speakers:
            for d in range(10):
                model.enroll(f"{s}:{d}", digits[s][d][:k])
        cache: dict[tuple, float] = {}

        def digit_score(owner, u):
            key = (owner, id(u))
            if key not in cache:
                cache[key] = model.score(f"{owner}:{u.label}", u).score
            return cache[key]

        rng = random.Random(args.seed)
        imp, base = [], []
        for owner in owners:
            for c in clips[owner]:
                ds = list(c.meta.get("words", c.meta.get("digits")))
                held = [digits[owner][d][k:] for d in ds]
                if all(held):
                    base.append(float(np.mean([digit_score(owner, rng.choice(h)) for h in held])))
                for other in speakers:
                    if other == owner:
                        continue
                    if clips[other]:
                        for oc in clips[other]:
                            segs = split_challenge(oc, list(oc.meta.get("words", c.meta.get("digits"))), oc.meta["prompt_onsets_sec"],
                                                   oc.meta["prompt_durations_sec"], args.tail_sec)
                            imp.append(float(np.mean([digit_score(owner, x) for x in segs])))
                    for _ in range(args.n_impostor):
                        imp.append(float(np.mean([digit_score(owner, rng.choice(digits[other][d])) for d in ds])))

        print(f"\n[{method}] 타인 {len(imp)}개, 평균 {np.mean(imp):.3f}")
        if base:
            e, t = eer(base, imp)
            print(f"  기준 (숫자 1개 영상 조합)      EER {e:5.1%} | 본인 평균 {np.mean(base):.3f} | 임계값 {t:.3f}")
        for delay in delays:
            gen = []
            for owner in owners:
                for c in clips[owner]:
                    segs = split_challenge(c, list(c.meta.get("words", c.meta.get("digits"))), c.meta["prompt_onsets_sec"],
                                           c.meta["prompt_durations_sec"], args.tail_sec, delay)
                    gen.append(float(np.mean([model.score(f"{owner}:{x.label}", x).score for x in segs])))
            e, t = eer(gen, imp)
            print(f"  챌린지 영상, 반응 지연 {delay:.1f}초   EER {e:5.1%} | 본인 평균 {np.mean(gen):.3f} | 임계값 {t:.3f}")
    print("\n챌린지 영상 본인 평균이 기준과 비슷하면 숫자를 잘라 쓰는 방식이 문제없다는 뜻입니다.")
    print("가장 낮은 EER 의 지연을 authenticate.py --delay 로 쓰세요.")


if __name__ == "__main__":
    main()
