# 립리딩 반자동 재학습 + 배포 (로직은 src/lipreading/retrain.py, release.py). GPU 가 있는 PC 에서 실행
# 1. 새 녹화 압축(.tar.gz/.tgz/.zip)을 data/raw 에 넣는다 (이미 있는 파일은 건너뜀)
# 2. 전처리 (이미 된 영상은 건너뜀)
# 3. 시드 여러 개(configs/lipreading.yaml retrain.seeds)로 화자 제외 평가: 챌린지 통과율, 다른 단어 챌린지 통과율, "그 외" 오인율
# 4. 지난 배포(GitHub Releases 최신 lipreading-v*)와 비교. 새 화자가 있으면 지난 모델도 처음 보는 그 화자들로만 비교
# 5. 관문을 통과하면 전체 화자로 최종 학습 -> 새 릴리스로 올리고 models/lipreading/ 도 교체
# 사용: python scripts/retrain_lipreading.py ~/Downloads/S004_raw.tar.gz      # 새 녹화 넣고 재학습, 통과하면 배포
#       python scripts/retrain_lipreading.py                                  # 지금 데이터로 재학습 (첫 배포도 이렇게)
#       python scripts/retrain_lipreading.py --no-publish                     # 평가와 최종 학습만, 배포 안 함
#       python scripts/retrain_lipreading.py --force                          # 관문 실패여도 배포 (사유를 릴리스 노트에 남김)
#       python scripts/retrain_lipreading.py --seeds 42 --epochs 2 --no-publish   # 빠른 동작 확인
# 필요: GitHub CLI (winget install GitHub.cli -> gh auth login), OLKAVS 가중치 models/olkavs/*.pt
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config, load_thresholds  # noqa: E402
from src.lipreading import release  # noqa: E402
from src.lipreading.retrain import (checkpoint_name, evaluate_model, gate, import_archive,  # noqa: E402
                                    load_challenges, loso_seed, retrain_rules, summarize)


def pct(x) -> str:
    return "-" if x is None else f"{x:.1%}"


def notes_text(m: dict) -> str:
    l, c = m["loso"], m["comparison"]
    lines = [f"화자 {len(m['speakers'])}명 {', '.join(m['speakers'])} | 단어 클립 {l['n_word_clips']}개 | "
             f"챌린지 녹화 {l['n_challenges']}개 | 시드 {m['seeds']}",
             "", "화자 제외 평가 (처음 보는 사람 기준, 시드 평균)",
             f"- 챌린지 통과 {pct(l['genuine_pass'])} | 다른 단어 챌린지 통과 {pct(l['wrong_pass'])}",
             f"- 단어 정확도 {pct(l['word_acc'])} | \"그 외\" 를 단어로 받아들임 {pct(l['other_as_word'])} | "
             f"단어를 \"그 외\" 로 놓침 {pct(l['word_as_other'])}",
             "- 화자별 챌린지 통과 " + ", ".join(f"{k} {pct(v)}" for k, v in l["per_speaker_pass"].items())]
    if c.get("previous"):
        lines += ["", f"지난 배포 {c['previous']} 와 비교 ({c['basis']})",
                  f"- 챌린지 통과 {pct(c['prev'].get('genuine_pass'))} -> {pct(c['cand'].get('genuine_pass'))}",
                  f"- \"그 외\" 오인 {pct(c['prev'].get('other_as_word'))} -> {pct(c['cand'].get('other_as_word'))}"]
    lines += ["", "관문 통과" if m["gate"]["passed"] else "관문 실패 (--force 로 배포): " + "; ".join(m["gate"]["reasons"])]
    return "\n".join(lines)


def main() -> None:
    cfg = load_config("lipreading")
    rules = retrain_rules(cfg)
    ap = argparse.ArgumentParser()
    ap.add_argument("archives", nargs="*", help="새 녹화 압축 파일 (<화자>/<세션>/<파일> 구조)")
    ap.add_argument("--raw", default=str(ROOT / "data/raw"))
    ap.add_argument("--data", default=str(ROOT / "data/processed"))
    ap.add_argument("--seeds", type=int, nargs="+", default=rules["seeds"])
    ap.add_argument("--epochs", type=int, default=None, help="빠른 동작 확인용 (기본: 설정값)")
    ap.add_argument("--skip-preprocess", action="store_true")
    ap.add_argument("--no-publish", action="store_true", help="배포하지 않고 평가와 최종 학습만")
    ap.add_argument("--force", action="store_true", help="관문을 통과하지 못해도 배포")
    args = ap.parse_args()

    publish = not args.no_publish
    if publish and not release.gh_available():
        sys.exit("배포하려면 GitHub CLI 가 필요합니다: winget install GitHub.cli -> gh auth login "
                 "(배포 없이 평가만: --no-publish)")
    if not cfg.get("audio", {}).get("enabled"):
        print("[warn] audio.enabled 가 꺼져 있어 영상만 쓰는 모델을 학습합니다.")
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
        cfg["train"]["freeze_epochs"] = min(cfg["train"]["freeze_epochs"], max(args.epochs - 1, 0))
    t_start = time.time()

    # 1. 압축 넣기
    for a in args.archives:
        c = import_archive(a, args.raw)
        print(f"[압축] {a}: 새 파일 {c['copied']}, 이미 있음 {c['exists']}, 무시 {c['ignored']}")

    # 2. 전처리
    if not args.skip_preprocess:
        print("\n[전처리] scripts/preprocess_videos.py")
        subprocess.run([sys.executable, str(ROOT / "scripts/preprocess_videos.py"), "--input", args.raw,
                        "--raw-root", args.raw, "--output", args.data], check=True)

    # 데이터
    from src.data import build_index
    from src.lipreading.dataset import load_samples
    from src.lipreading.model import load_checkpoint, resolve_device

    device = resolve_device(cfg["train"].get("device", "auto"))
    n_words = cfg["num_classes"] - 1
    raw_root = args.raw if cfg.get("audio", {}).get("enabled") else None
    samples, skipped = load_samples(build_index(args.data), cfg["train"]["min_valid"], raw_root,
                                    cfg["train"].get("digits_as_other", False), n_words)
    items = load_challenges(args.data)
    speakers = sorted({s.speaker_id for s in samples})
    print(f"\n[데이터] 화자 {len(speakers)}명 {speakers}, 단어 클립 {len(samples)}개 (제외 {skipped}), "
          f"챌린지 녹화 {len(items)}개, device={device}")
    if len(speakers) < 2:
        sys.exit("화자가 2명 이상이어야 화자 제외 평가를 할 수 있습니다.")

    # 지난 배포
    name = checkpoint_name(cfg)
    work = ROOT / cfg["results_dir"] / "retrain"
    prev = None
    if release.gh_available():
        try:
            prev = release.previous_release(rules["release_prefix"], work / "previous", name)
        except Exception as e:  # noqa: BLE001  권한/네트워크 문제여도 평가는 계속, 배포 단계에서 다시 실패한다
            print(f"[warn] 지난 배포를 받지 못했습니다: {e}")
    print(f"[지난 배포] {prev[0] if prev else '없음 (첫 배포)'}")

    # 3. 화자 제외 평가
    print(f"\n[평가] 시드 {args.seeds} x 화자 {len(speakers)}명")
    runs = [loso_seed(samples, items, cfg, s, device) for s in args.seeds]
    loso = summarize(samples, items, runs, cfg)
    print(f"  챌린지 통과 {pct(loso['genuine_pass'])}, 다른 단어 통과 {pct(loso['wrong_pass'])}, "
          f"\"그 외\" 오인 {pct(loso['other_as_word'])}, 화자별 {loso['per_speaker_pass']}")

    # 4. 비교 기준 맞추기
    comparison: dict = {"previous": prev[0] if prev else None}
    cand_cmp, prev_cmp = loso, None
    if prev:
        pm = prev[1]
        new_spk = sorted(set(speakers) - set(pm.get("speakers", [])))
        if new_spk and prev[2] is not None:
            # 새 화자: 지난 모델도 처음 보는 사람이므로 같은 클립으로 바로 비교할 수 있다
            cand_cmp = summarize(samples, items, runs, cfg, new_spk)
            prev_cmp = evaluate_model(load_checkpoint(prev[2], device),
                                      [s for s in samples if s.speaker_id in new_spk],
                                      [it for it in items if it.speaker_id in new_spk], cfg, device)
            comparison["basis"] = f"새 화자 {', '.join(new_spk)} 의 녹화로 두 모델 비교"
        else:
            prev_cmp = pm.get("loso", {})
            comparison["basis"] = "지난 배포의 화자 제외 평가 결과와 비교"
        comparison["cand"] = {k: cand_cmp.get(k) for k in ("genuine_pass", "wrong_pass", "other_as_word")}
        comparison["prev"] = {k: prev_cmp.get(k) for k in ("genuine_pass", "wrong_pass", "other_as_word")}
        print(f"\n[비교] {comparison['basis']}\n  챌린지 통과 {pct(comparison['prev']['genuine_pass'])} -> "
              f"{pct(comparison['cand']['genuine_pass'])}, \"그 외\" 오인 {pct(comparison['prev']['other_as_word'])}"
              f" -> {pct(comparison['cand']['other_as_word'])}")
    ok, reasons = gate({**cand_cmp, "wrong_pass": loso["wrong_pass"]}, prev_cmp, rules)
    print(f"\n[관문] {'통과' if ok else '실패: ' + '; '.join(reasons)}")

    tag = release.next_tag(release.list_tags(), rules["release_prefix"]) if release.gh_available() else "local"
    out_dir = work / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = {"tag": tag, "created": datetime.now().isoformat(timespec="seconds"), "speakers": speakers,
               "seeds": args.seeds, "checkpoint": name,
               "config": {"clip_frames": cfg["clip_frames"], "delay_sec": cfg["delay_sec"],
                          "predict_delay_sec": (cfg.get("predict") or {}).get("delay_sec"),
                          "challenge_thr": load_thresholds().challenge_thr, "epochs": cfg["train"]["epochs"]},
               "loso": loso, "comparison": comparison,
               "gate": {"passed": ok, "reasons": reasons, "forced": bool(args.force and not ok)}}
    metrics_path = out_dir / release.METRICS_NAME
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    if not ok and not args.force:
        print(f"\n배포하지 않습니다 (평가 결과: {metrics_path}). 그래도 올리려면 --force")
        return

    # 5. 최종 학습 (전체 화자, 첫 시드)
    from src.common.config import set_seed
    from src.lipreading.model import save_checkpoint
    from src.lipreading.train import fit

    print(f"\n[최종 학습] 전체 화자 {len(speakers)}명, seed {args.seeds[0]}")
    fcfg = {**cfg, "seed": args.seeds[0]}
    set_seed(args.seeds[0])
    final, _ = fit(samples, [], fcfg, device, True, log=lambda *a: None)
    ckpt = out_dir / name
    save_checkpoint(ckpt, final, fcfg, {"speakers": speakers, "release": tag, "loso": metrics["loso"]})
    print(f"  후보 체크포인트: {ckpt}")

    if not publish:
        print(f"\n배포 안 함 (--no-publish). 결과: {out_dir}  ({(time.time() - t_start) / 60:.0f}분)")
        return
    url = release.publish(tag, [ckpt, metrics_path], notes_text(metrics))
    dst = ROOT / "models/lipreading" / name
    if dst.exists():
        shutil.copy2(dst, out_dir / f"replaced_{name}")   # 이 PC 의 이전 파일 (릴리스가 없던 첫 배포 대비)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ckpt, dst)
    shutil.copy2(metrics_path, dst.parent / release.METRICS_NAME)
    print(f"\n배포 완료: {tag} {url}\n이 PC 의 {dst} 도 교체했습니다. 다른 PC: python scripts/fetch_lipreading_model.py"
          f"  ({(time.time() - t_start) / 60:.0f}분)")


def exit_ok() -> None:
    # 이 PC(Windows, torch 2.14 cu126)에서 GPU 학습을 한 프로세스는 끝날 때 0xC0000409 로 죽는다.
    # 작업이 다 끝난 뒤 DLL 정리 단계에서 나는 것이라 os._exit 로도 피할 수 없다.
    # 예약 실행에서 실패로 보이지 않도록, 출력을 비우고 TerminateProcess 로 정리 단계 없이 끝낸다.
    sys.stdout.flush()
    sys.stderr.flush()
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = wintypes.HANDLE   # 핸들이 64비트로 넘어가야 한다
        k.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k.TerminateProcess(k.GetCurrentProcess(), 0)
    os._exit(0)


if __name__ == "__main__":
    main()
    exit_ok()   # 오류(sys.exit, 예외)는 여기까지 오지 않으므로 실패 종료 코드가 그대로 남는다
