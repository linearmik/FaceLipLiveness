# 입-소리 동기 방법 비교: 자기 영상 + 자기 소리 vs 자기 영상 + 다른 영상 소리 (원본 녹화 폴더에서 바로)
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocess import process_video_full  # noqa: E402
from src.preprocess.landmarker import FaceLandmarker  # noqa: E402
from src.voice import read_wav, speech_frames, sync_score  # noqa: E402


def auc(own, other) -> float:
    own, other = np.asarray(own), np.asarray(other)
    return float(np.mean(own[:, None] > other[None, :]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="녹화 폴더 (예: data/raw/S001/20261201_s1). 여러 사람 폴더를 주면 다른 사람 소리로도 비교")
    ap.add_argument("--n-swap", type=int, default=3, help="영상마다 섞어 볼 다른 영상 소리 수")
    ap.add_argument("--max-clips", type=int, default=40, help="폴더마다 최대 영상 수 (SyncNet 이 CPU 에서 느려서)")
    ap.add_argument("--no-syncnet", action="store_true")
    ap.add_argument("--only", default="", help="이 이름으로 시작하는 영상만 (예: challenge = 실제 인증과 같은 챌린지 영상)")
    args = ap.parse_args()

    if not args.no_syncnet:
        from src.voice.syncnet import best_device
        print(f"SyncNet 계산 장치: {best_device()} (cuda = NVIDIA GPU, mps = 맥 GPU)")
    clips = []
    lmk = FaceLandmarker(video_mode=True)
    try:
        for d in args.dirs:
            vids = [v for v in sorted(Path(d).glob(f"{args.only}*.mp4")) if v.with_suffix(".wav").exists()][:args.max_clips]
            for v in vids:
                side = json.loads(v.with_suffix(".json").read_text(encoding="utf-8"))
                utt, frames = process_video_full(v, "word", "", Path(d).parent.name, landmarker=lmk,
                                                 sync_crops=not args.no_syncnet)
                x, sr = read_wav(v.with_suffix(".wav"))
                start = max(0.0, (side.get("prompt_onsets_sec") or [0.0])[0] - 0.2)
                c = {"name": f"{Path(d).parent.name}/{v.stem}", "spk": Path(d).parent.name, "utt": utt, "audio": x,
                     "sr": sr, "off": float(side.get("audio_offset_sec", 0.0)), "start": start}
                if not args.no_syncnet:
                    from src.voice.syncnet import aud_feats, crops_array, lip_feats
                    crops = crops_array(frames)
                    c["lip"], c["aud"] = lip_feats(crops), aud_feats(x, sr, c["off"], len(crops))
                clips.append(c)
                print(f"  준비 {c['name']}", flush=True)
    finally:
        lmk.close()
    if len(clips) < 2:
        sys.exit("소리(.wav)가 있는 영상이 2개 이상 필요합니다.")

    rng = np.random.default_rng(0)
    methods = {"envelope (level)": {}, "envelope (delta, -4~+1)": {"mode": "delta", "lag_range": (-4, 1)}}
    print()
    for name, kw in methods.items():
        own, same, diff = [], [], []
        for i, c in enumerate(clips):
            u = c["utt"]
            own.append(sync_score(u.lip_lm, u.valid, u.fps, c["audio"], c["sr"], c["off"], c["start"], **kw)[0])
            for j in rng.choice([k for k in range(len(clips)) if k != i], min(args.n_swap, len(clips) - 1), replace=False):
                o = clips[j]
                r = sync_score(u.lip_lm, u.valid, u.fps, o["audio"], o["sr"], c["off"], c["start"], **kw)[0]
                (same if o["spk"] == c["spk"] else diff).append(r)
        line = f"{name:<26} 자기 {np.mean(own):+.2f} | 같은 사람 다른 영상 {np.mean(same) if same else float('nan'):+.2f} (구별률 {auc(own, same) if same else float('nan'):.0%})"
        print(line + (f" | 다른 사람 {np.mean(diff):+.2f} (구별률 {auc(own, diff):.0%})" if diff else ""))
    if not args.no_syncnet:
        from src.common.metrics import eer
        from src.voice.syncnet import conf_from_feats
        for speech_only in (False, True):
            own, same, diff, offs = [], [], [], []
            rng = np.random.default_rng(1)
            for i, c in enumerate(clips):
                sf = int(c["start"] * 25)
                n = len(c["lip"]) + 4
                act = lambda o: speech_frames(o["audio"], o["sr"], c["off"], n, 25.0) if speech_only else None
                r, off = conf_from_feats(c["lip"], c["aud"], sf, active=act(c))
                own.append(r)
                offs.append(off)
                for j in rng.choice([k for k in range(len(clips)) if k != i], min(args.n_swap, len(clips) - 1), replace=False):
                    o = clips[j]
                    (same if o["spk"] == c["spk"] else diff).append(conf_from_feats(c["lip"], o["aud"], sf, active=act(o))[0])
            name = "syncnet 말한 구간만" if speech_only else "syncnet (확신도)"
            line = f"{name:<26} 자기 {np.mean(own):+.2f} | 같은 사람 다른 영상 {np.mean(same) if same else float('nan'):+.2f} (구별률 {auc(own, same) if same else float('nan'):.0%})"
            print(line + (f" | 다른 사람 {np.mean(diff):+.2f} (구별률 {auc(own, diff):.0%})" if diff else ""))
            if diff:
                e, thr = eer(own, diff)
                tops = []
                for frr in (0.05, 0.10):
                    t = float(np.quantile(own, frr))
                    tops.append(f"본인 거부 {frr:.0%} 일 때 임계값 {t:.2f}, 다른 사람 통과 {np.mean(np.array(diff) >= t):.0%}")
                print("   " + " / ".join(tops) + f" / EER {e:.1%} (임계값 {thr:.2f})")
        print(f"   syncnet 어긋남 중앙값 {int(np.median(offs))}프레임 (0 근처면 녹음 시각 맞춤이 잘 된 것)")
    print("\n구별률 = 자기 소리 점수가 다른 소리 점수보다 높을 확률 (50% 동전 던지기, 100% 완벽)")


if __name__ == "__main__":
    main()
