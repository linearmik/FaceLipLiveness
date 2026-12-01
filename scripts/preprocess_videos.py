# data/raw/<speaker>/<session>/<utt_type>[_<label>]_r<n>.mp4 -> data/processed/...npz
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.types import UTT_TYPES  # noqa: E402
from src.preprocess import process_video, save_utterance  # noqa: E402

VIDEO_EXTS = {".mp4", ".avi", ".mov"}


def parse_name(stem: str) -> tuple[str, str]:
    # fixed_r1 -> 본인 문장, fixed_S001_r1 -> S001 문장 모방
    parts = stem.split("_")
    utt_type = parts[0]
    if utt_type not in UTT_TYPES:
        raise ValueError(f"알 수 없는 발화 종류: {stem}")
    if utt_type == "fixed":
        return utt_type, parts[1] if len(parts) >= 3 else "fixed"
    if len(parts) < 2:
        raise ValueError(f"라벨이 없습니다: {stem}")
    return utt_type, parts[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(ROOT / "data/raw"))
    ap.add_argument("--raw-root", default=str(ROOT / "data/raw"))
    ap.add_argument("--output", default=str(ROOT / "data/processed"))
    ap.add_argument("--model", default=str(ROOT / "models/face_landmarker.task"))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--min-valid", type=float, default=0.8)
    args = ap.parse_args()

    raw_root, out_root = Path(args.raw_root).resolve(), Path(args.output)  # 상대, 절대 경로 섞여도 되게
    videos = sorted(p for p in Path(args.input).resolve().rglob("*") if p.suffix.lower() in VIDEO_EXTS)
    if not videos:
        print(f"영상이 없습니다: {args.input}")
        return

    n_ok = n_low = n_fail = 0
    for vid in videos:
        vid = vid.resolve()
        rel = vid.relative_to(raw_root.resolve())

        dst = (out_root / rel).with_suffix(".npz")
        if dst.exists() and not args.overwrite:
            continue
        try:
            utt_type, label = parse_name(vid.stem)
            meta_path = vid.parent / "meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            sidecar = vid.with_suffix(".json")  # 녹화 도구가 남긴 영상별 정보 (챌린지 시작 시점 등)
            if sidecar.exists():
                meta.update(json.loads(sidecar.read_text(encoding="utf-8")))
            utt = process_video(vid, utt_type, label, speaker_id=rel.parts[0],
                                meta=meta, model_path=args.model)
            save_utterance(dst, utt)
            if vid.with_suffix(".wav").exists():  # 목소리 개인화, 입-소리 동기 검사용
                shutil.copy2(vid.with_suffix(".wav"), dst.with_suffix(".wav"))
        except Exception as e:
            n_fail += 1
            print(f"[fail] {rel}: {e}")
            continue
        flag = "ok " if utt.is_usable(args.min_valid) else "LOW"
        n_ok += flag == "ok "
        n_low += flag == "LOW"
        print(f"[{flag}] {rel}  T={utt.num_frames}  valid={utt.valid_ratio:.2f}")

    print(f"\n완료: ok {n_ok}, 유효 프레임 부족 {n_low}, 실패 {n_fail}")


if __name__ == "__main__":
    main()
