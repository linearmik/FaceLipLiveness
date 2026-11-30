# 목소리 개인화 + 입-소리 동기 검사 평가 (소리를 녹음한 팀 녹화 영상 필요)
# 목소리: 단어 영상 소리로 등록 -> 챌린지 영상 소리로 인증. 같은 날, 처음 보는 날 사람별 EER (예전 숫자 녹화도 등록에 씀)
# 동기: 자기 입 + 자기 소리 vs 자기 입 + 다른 사람 소리(더빙 공격) 의 상관 점수 EER
from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config  # noqa: E402
from src.common.metrics import eer  # noqa: E402
from src.personalization import load_default_personalizer  # noqa: E402
from src.preprocess import load_utterance  # noqa: E402
from src.voice import clip_audio, crop, sync_score  # noqa: E402


ENROLL_PREFIX = ("word_", "digit_")  # 단어 녹화(그 외 단어 포함) + 예전 숫자 녹화


class CachedEmbedder:
    def __init__(self, embed):
        self.embed, self.cache = embed, {}

    def __call__(self, audio, sr):
        k = id(audio)
        if k not in self.cache:
            self.cache[k] = (audio, self.embed(audio, sr))  # audio 도 붙잡아 두어 id 가 재사용되지 않게
        return self.cache[k][1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/processed"))
    ap.add_argument("--template", default=None, choices=[None, "mean", "nearest"], help="기본값: configs 설정")
    ap.add_argument("--n-impostor", type=int, default=10, help="챌린지 영상이 없는 타인: 단어 소리 3개 이어 붙인 조합 수")
    ap.add_argument("--min-valid", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results/voice"))
    args = ap.parse_args()

    cfg = load_config("personalization")
    lead, max_lag = cfg.get("voice", {}).get("lead_sec", 0.2), cfg.get("sync", {}).get("max_lag_frames", 5)
    clips = defaultdict(lambda: defaultdict(lambda: {"enroll": [], "challenge": []}))  # 화자 -> 세션 -> 종류 -> [(발화, 소리, sr, 어긋남, 말소리)]
    for p in sorted(Path(args.data).rglob("*.npz")):
        if not p.name.startswith(ENROLL_PREFIX + ("challenge_",)):
            continue
        u = load_utterance(p)
        a = clip_audio(p, u.meta)
        if a is None or not u.is_usable(args.min_valid):
            continue
        x, sr, off = a
        speech = crop(x, sr, off, max(0.0, (u.meta.get("prompt_onsets_sec") or [0.0])[0] - lead))
        clips[u.speaker_id][p.parent.name]["challenge" if u.utt_type == "challenge" else "enroll"].append((u, x, sr, off, speech))
    if not clips:
        sys.exit("소리(.wav)가 있는 영상이 없습니다. 새 녹화 도구로 소리와 함께 찍고 전처리해 주세요.")
    speakers = sorted(clips)
    print("소리 있는 영상: " + " | ".join(
        f"{s} " + ", ".join(f"{sess[4:8]} 등록용 {len(v['enroll'])} 챌린지 {len(v['challenge'])}" for sess, v in sorted(ss.items()))
        for s, ss in clips.items()))

    model = load_default_personalizer("voice")
    if args.template:
        model.template = args.template
    model.embed = CachedEmbedder(model.embed)
    rng = random.Random(args.seed)

    def impostors(owner: str, n_len: int = 3) -> tuple[list, dict]:
        out, src = [], defaultdict(list)
        for other in speakers:
            if other == owner:
                continue
            ch = [c[4] for s in clips[other].values() for c in s["challenge"]]
            if ch:
                src[other] += ch
            else:
                dg = [c[4] for s in clips[other].values() for c in s["enroll"]]
                for _ in range(args.n_impostor if len(dg) >= n_len else 0):
                    src[f"{other}조합"].append(np.concatenate(rng.sample(dg, n_len)))
        for v in src.values():
            out += v
        return out, src

    rows = []
    print("\n[목소리 개인화] 단어 영상 소리로 등록 -> 챌린지 영상 소리로 인증")
    for kind in ("같은 날", "처음 보는 날"):
        g_all, i_all = [], []
        for owner in speakers:
            imp, src = impostors(owner)
            for ea in sorted(clips[owner]):
                enroll = [c[4] for c in clips[owner][ea]["enroll"]]
                if not enroll:
                    continue
                model.enroll(owner, enroll)
                i = [model.score(owner, x).score for x in imp]
                for tb in sorted(clips[owner]):
                    if (tb == ea) != (kind == "같은 날"):
                        continue
                    g = [model.score(owner, c[4]).score for c in clips[owner][tb]["challenge"]]
                    if not g or not i:
                        continue
                    e, thr = eer(g, i)
                    g_all += g
                    i_all += i
                    rows.append({"test": kind, "speaker": owner, "enroll": ea, "challenge_day": tb, "eer": e,
                                 "genuine_mean": float(np.mean(g)), "impostor_mean": float(np.mean(i)), "threshold": thr})
                    print(f"  {kind:<7} {owner} {ea[4:8]} 등록 -> {tb[4:8]} 인증  EER {e:5.1%} | 본인 {np.mean(g):.3f} "
                          f"| 타인 {np.mean(i):.3f} (" + ", ".join(f"{k} {np.mean([model.score(owner, x).score for x in v]):.2f}"
                                                         for k, v in src.items()) + ")")
        if g_all:
            sel = [r for r in rows if r["test"] == kind]
            e, thr = eer(g_all, i_all)
            print(f"  -> {kind} 사람별 EER 평균 {np.mean([r['eer'] for r in sel]):.1%}, 합친 EER {e:.1%}, 합친 임계값 {thr:.3f}")

    print("\n[입-소리 동기] 자기 입 + 자기 소리 vs 자기 입 + 다른 사람 소리 (더빙 공격)")
    allc = [(s, c) for s in speakers for ss in clips[s].values() for c in ss["challenge"] + ss["enroll"]]
    gen, imp, lags = [], [], []
    for s, (u, x, sr, off, _) in allc:
        start = max(0.0, (u.meta.get("prompt_onsets_sec") or [0.0])[0] - lead)
        r, lag = sync_score(u.lip_lm, u.valid, u.fps, x, sr, off, start, max_lag)
        gen.append(r)
        lags.append(lag)
        others = [c for t, c in allc if t != s]
        for (_, x2, sr2, off2, _) in rng.sample(others, min(3, len(others))):
            imp.append(sync_score(u.lip_lm, u.valid, u.fps, x2, sr2, off, start, max_lag)[0])
    if gen and imp:
        e, thr = eer(gen, imp)
        print(f"  EER {e:.1%} | 진짜 평균 {np.mean(gen):.3f} | 더빙 평균 {np.mean(imp):.3f} | 임계값 {thr:.3f} "
              f"| 어긋남 중앙값 {int(np.median(lags))}프레임 ({len(gen)}개, 더빙 {len(imp)}개)")
        rows.append({"test": "sync", "speaker": "all", "enroll": "", "challenge_day": "", "eer": e,
                     "genuine_mean": float(np.mean(gen)), "impostor_mean": float(np.mean(imp)), "threshold": thr})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\n결과: {out / 'summary.csv'}")
    print("임계값은 thresholds.yaml 의 personal_thr(목소리), sync_thr(동기)에 넣으면 됨")


if __name__ == "__main__":
    main()
