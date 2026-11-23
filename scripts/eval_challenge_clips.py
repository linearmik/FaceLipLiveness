# 실제 챌린지 영상(숫자 3개 이어 말하기) 평가: 숫자 1개 영상으로 등록 -> 챌린지 영상을 숫자 구간으로 잘라 채점
from __future__ import annotations

import argparse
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
    ap.add_argument("--delays", default="0,0.1,0.2,0.3", help="숫자 표시 후 반응 지연(초) 후보")
    ap.add_argument("--n-enroll", type=int, default=3, help="숫자당 등록 발화 수")
    ap.add_argument("--tail-sec", type=float, default=0.5)
    ap.add_argument("--min-valid", type=float, default=0.8)
    args = ap.parse_args()

    digits: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    clips: dict[str, list] = defaultdict(list)
    for p in sorted(Path(args.data).rglob("*.npz")):
        if not p.name.startswith(("digit_", "challenge_")):
            continue
        u = load_utterance(p)
        if not u.is_usable(args.min_valid):
            continue
        if u.utt_type == "digit" and u.label.isdigit() and len(digits[u.speaker_id][int(u.label)]) < args.n_enroll:
            digits[u.speaker_id][int(u.label)].append(u)
        elif u.utt_type == "challenge" and u.meta.get("prompt_onsets_sec"):
            clips[u.speaker_id].append(u)
    owners = [s for s in sorted(digits) if all(len(digits[s][d]) >= 2 for d in range(10))]
    if len(owners) < 2 or not any(clips[s] for s in owners):
        sys.exit("숫자 등록 영상이 있는 화자 2명 이상과 챌린지 영상이 필요합니다.")
    print("화자별 챌린지 영상: " + ", ".join(f"{s} {len(clips[s])}개" for s in owners))

    delays = [float(x) for x in args.delays.split(",")]
    print(f"\n{'방법':<10}" + "".join(f"{f'지연 {d:.1f}초':>22}" for d in delays))
    for method in args.methods.split(","):
        model = load_default_personalizer(method)
        for s in owners:
            for d in range(10):
                model.enroll(f"{s}:{d}", digits[s][d])
        cells = []
        for delay in delays:
            g, i = [], []
            for owner in owners:
                for spk in owners:
                    for c in clips[spk]:
                        m = c.meta
                        segs = split_challenge(c, list(m["digits"]), m["prompt_onsets_sec"],
                                               m["prompt_durations_sec"], args.tail_sec, delay)
                        sc = float(np.mean([model.score(f"{owner}:{x.label}", x).score for x in segs]))
                        (g if spk == owner else i).append(sc)
            e, t = eer(g, i)
            cells.append(f"{e:6.1%} (본인 {np.mean(g):.2f}, 타인 {np.mean(i):.2f})")
        print(f"{method:<10}" + "".join(f"{c:>22}" for c in cells))
    print("\n같은 날 녹화한 숫자 영상으로 등록했다면 같은 날 결과입니다. 가장 낮은 EER 의 지연을 --delay 로 쓰세요.")


if __name__ == "__main__":
    main()
