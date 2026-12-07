# ④ 립리딩 재학습 + 배포 관문 (scripts/retrain_lipreading.py 가 사용)
# 새 녹화 압축 풀기 -> (전처리) -> 시드 여러 개로 화자 제외(LOSO) 평가 -> 지난 배포와 비교 -> 통과하면 전체 화자로 최종 학습
# 같은 데이터로 다시 학습해도 챌린지 통과율이 ±15%p 흔들려서, 시드 하나 결과로 배포를 정하지 않는다
# 챌린지 채점은 인증과 같은 predict() 경로를 쓴다 (클립 구간, 음성 정렬, challenge_thr 모두 같음)
from __future__ import annotations

import re
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np

from src.common.config import load_config, set_seed
from src.common.types import Challenge, Utterance
from src.lipreading.audio import AudioTrack, load_wav, shift_to_video

SPEAKER_RE = re.compile(r"S\d+")
SAFE_NAME_RE = re.compile(r"[\w.-]+")
RAW_EXTS = {".mp4", ".json", ".wav"}


# ---------------------------------------------------------------- 녹화 압축 풀기

def raw_target(member: str) -> PurePosixPath | None:
    # 압축 안 경로 -> data/raw 아래 <화자>/<세션>/<파일>. 앞에 폴더가 더 붙어 있어도(data/raw/S004/...) 받는다
    # 녹화 도구가 만든 파일(.mp4 .json .wav)만, 이름에 경로 조작 문자가 없을 때만 받는다
    parts = PurePosixPath(member.replace("\\", "/")).parts
    if len(parts) < 3 or not SPEAKER_RE.fullmatch(parts[-3]):
        return None
    spk, session, name = parts[-3:]
    if not (SAFE_NAME_RE.fullmatch(session) and SAFE_NAME_RE.fullmatch(name)) or name.startswith("."):
        return None
    if PurePosixPath(name).suffix.lower() not in RAW_EXTS:
        return None
    return PurePosixPath(spk, session, name)


def import_archive(archive: str | Path, raw_root: str | Path) -> dict[str, int]:
    # 압축을 직접 풀지 않고 파일 내용만 읽어 정해진 위치에 쓴다 (압축 안의 경로를 그대로 믿지 않음)
    # 이미 있는 파일은 건너뛴다. 반환: {"copied", "exists", "ignored"}
    raw_root = Path(raw_root)
    counts = {"copied": 0, "exists": 0, "ignored": 0}

    def put(name: str, read) -> None:
        rel = raw_target(name)
        if rel is None:
            counts["ignored"] += 1
            return
        dst = raw_root.joinpath(*rel.parts)
        if dst.exists():
            counts["exists"] += 1
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(read())
        counts["copied"] += 1

    archive = Path(archive)
    if archive.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                if not info.is_dir():
                    put(info.filename, lambda i=info: z.read(i))
    else:
        with tarfile.open(archive) as t:
            for m in t.getmembers():
                if m.isfile():
                    put(m.name, lambda m=m: t.extractfile(m).read())
    return counts


# ---------------------------------------------------------------- 챌린지 녹화 채점

@dataclass
class ChallengeItem:
    key: str                 # data/processed 기준 상대 경로 (seed 사이 비교용)
    speaker_id: str
    utt: Utterance
    challenge: Challenge
    t0: float                # 첫 단어가 뜬 시각 (영상 기준 초)
    audio: AudioTrack | None


def load_challenges(processed: str | Path) -> list[ChallengeItem]:
    # 전처리된 challenge_*.npz (+ 옆의 .wav). 음성은 영상 0초에 맞춘다 (인증과 같은 방식)
    from src.preprocess.io import load_utterance

    processed = Path(processed)
    out = []
    for p in sorted(processed.rglob("challenge_*.npz")):
        utt = load_utterance(p)
        m = utt.meta
        if not m.get("words") or not m.get("prompt_onsets_sec"):
            continue
        wav = p.with_suffix(".wav")
        audio = shift_to_video(load_wav(wav), float(m.get("audio_offset_sec") or 0.0)) if wav.exists() else None
        ch = Challenge(p.stem, [int(w) for w in m["words"]], m.get("text", ""), float(m.get("slot_sec", 1.5)), 0.0, 0.0)
        out.append(ChallengeItem(p.relative_to(processed).as_posix(), utt.speaker_id, utt, ch,
                                 float(m["prompt_onsets_sec"][0]), audio))
    return out


def wrong_words(words: list[int], n_words: int, rng: np.random.Generator) -> list[int]:
    # 같은 영상을 "다른 단어 챌린지" 로 채점할 단어: 자리마다 원래 단어와 다르고 서로 겹치지 않게
    pool = [w for w in range(n_words) if w not in words]
    if len(pool) < len(words):
        raise ValueError("단어 수가 너무 적어 다른 단어 챌린지를 만들 수 없습니다.")
    return [int(w) for w in rng.choice(pool, size=len(words), replace=False)]


def score_challenges(classifier, items: list[ChallengeItem], n_words: int, seed: int = 0) -> dict[str, bool | dict]:
    # 아이템마다 (본인 챌린지 통과, 다른 단어 챌린지 통과). 다른 단어로 통과하면 안 된다
    from src.lipreading.predict import predict

    rng = np.random.default_rng(seed)
    out = {}
    for it in items:
        genuine = predict(it.utt, it.challenge, it.t0, classifier=classifier, audio=it.audio).passed
        wrong_ch = Challenge(it.challenge.challenge_id, wrong_words(it.challenge.words, n_words, rng), "",
                             it.challenge.slot_sec, 0.0, 0.0)
        wrong = predict(it.utt, wrong_ch, it.t0, classifier=classifier, audio=it.audio).passed
        out[it.key] = {"genuine": bool(genuine), "wrong": bool(wrong)}
    return out


def pass_rates(scores: dict, keys: list[str] | None = None) -> dict[str, float | None]:
    ks = [k for k in (scores if keys is None else keys) if k in scores]
    if not ks:
        return {"genuine_pass": None, "wrong_pass": None, "n": 0}
    return {"genuine_pass": float(np.mean([scores[k]["genuine"] for k in ks])),
            "wrong_pass": float(np.mean([scores[k]["wrong"] for k in ks])), "n": len(ks)}


# ---------------------------------------------------------------- 화자 제외 평가

def loso_seed(samples, items: list[ChallengeItem], cfg: dict, seed: int, device: str, log=print) -> dict:
    # 시드 하나: 화자마다 그 화자를 뺀 모델로 단어 클립과 챌린지 녹화를 채점
    from src.lipreading.predict import make_classifier
    from src.lipreading.train import fit, predict_samples

    cfg = {**cfg, "seed": seed}
    set_seed(seed)
    n_words = cfg["num_classes"] - 1
    probs = np.zeros((len(samples), cfg["num_classes"]))
    scores: dict = {}
    for spk in sorted({s.speaker_id for s in samples}):
        tr = [s for s in samples if s.speaker_id != spk]
        te = [i for i, s in enumerate(samples) if s.speaker_id == spk]
        log(f"  [seed {seed}] 평가 화자 {spk}: 학습 클립 {len(tr)}, 평가 클립 {len(te)}")
        model, _ = fit(tr, [], cfg, device, True, log=lambda *a: None)
        probs[te] = predict_samples(model, [samples[i] for i in te], cfg, device)
        scores.update(score_challenges(make_classifier(model, cfg, device),
                                       [it for it in items if it.speaker_id == spk], n_words, seed))
    return {"seed": seed, "probs": probs, "scores": scores}


def word_metrics(samples, probs: np.ndarray, cfg: dict, idx: list[int] | None = None) -> dict:
    from src.lipreading.train import _report

    idx = list(range(len(samples))) if idx is None else idx
    if not idx:
        return {}
    r = _report([samples[i] for i in idx], probs[idx], cfg)
    return {k: r[k] for k in ("acc", "word_acc", "other_as_word", "word_as_other", "confusing_pairs")}


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def summarize(samples, items: list[ChallengeItem], runs: list[dict], cfg: dict,
              speakers: list[str] | None = None) -> dict:
    # 시드 평균. speakers 를 주면 그 화자들만 (새 화자 비교용)
    idx = [i for i, s in enumerate(samples) if speakers is None or s.speaker_id in speakers]
    keys = [it.key for it in items if speakers is None or it.speaker_id in speakers]
    per_seed = []
    for r in runs:
        w = word_metrics(samples, r["probs"], cfg, idx)
        c = pass_rates(r["scores"], keys)
        per_seed.append({"seed": r["seed"], **c, **{k: w.get(k) for k in ("word_acc", "other_as_word", "word_as_other")}})
    out = {k: _mean([p[k] for p in per_seed]) for k in ("genuine_pass", "wrong_pass", "word_acc", "other_as_word",
                                                         "word_as_other")}
    out["n_challenges"] = len(keys)
    out["n_word_clips"] = len(idx)
    out["per_seed"] = per_seed
    if speakers is None:
        out["per_speaker_pass"] = {
            spk: _mean([pass_rates(r["scores"], [it.key for it in items if it.speaker_id == spk])["genuine_pass"]
                        for r in runs])
            for spk in sorted({it.speaker_id for it in items})}
    return out


def evaluate_model(model_cfg: tuple, samples, items: list[ChallengeItem], cfg: dict, device: str) -> dict:
    # 이미 학습된 모델(지난 배포)을 주어진 클립으로 채점 -> summarize 와 같은 키
    from src.lipreading.predict import make_classifier
    from src.lipreading.train import predict_samples

    model, mcfg = model_cfg
    probs = predict_samples(model, samples, mcfg, device) if samples else np.zeros((0, cfg["num_classes"]))
    scores = score_challenges(make_classifier(model, mcfg, device), items, cfg["num_classes"] - 1, 0)
    w = word_metrics(samples, probs, mcfg) if samples else {}
    return {**pass_rates(scores), **{k: w.get(k) for k in ("word_acc", "other_as_word", "word_as_other")},
            "n_word_clips": len(samples)}


# ---------------------------------------------------------------- 배포 관문

def gate(cand: dict, prev: dict | None, rules: dict) -> tuple[bool, list[str]]:
    # cand / prev: {"genuine_pass", "wrong_pass", "other_as_word"} (같은 클립 기준으로 맞춘 값)
    # 지난 배포와 상관없이 최소 통과율, 보안 기준을 보고, prev 가 있으면 지난 배포와 비교한다. 반환: (통과, 사유 목록)
    margin = rules.get("margin", 0.05)
    reasons = []
    if cand.get("genuine_pass") is not None and cand["genuine_pass"] < rules.get("min_genuine_pass", 0.3):
        reasons.append(f"챌린지 통과 {cand['genuine_pass']:.1%} < 최소 {rules.get('min_genuine_pass', 0.3):.0%}")
    if cand.get("wrong_pass") is not None and cand["wrong_pass"] > rules.get("max_wrong_pass", 0.05):
        reasons.append(f"다른 단어 챌린지 통과 {cand['wrong_pass']:.1%} > 허용 {rules.get('max_wrong_pass', 0.05):.0%}")
    if prev:
        g, pg = cand.get("genuine_pass"), prev.get("genuine_pass")
        if g is not None and pg is not None and g < pg - margin:
            reasons.append(f"챌린지 통과 {g:.1%} < 지난 배포 {pg:.1%} - {margin:.0%}")
        o, po = cand.get("other_as_word"), prev.get("other_as_word")
        if o is not None and po is not None and o > po + margin:
            reasons.append(f'"그 외" 를 단어로 받아들임 {o:.1%} > 지난 배포 {po:.1%} + {margin:.0%}')
    return not reasons, reasons


def retrain_rules(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config("lipreading")
    r = {"seeds": [42, 1, 2], "margin": 0.05, "min_genuine_pass": 0.3, "max_wrong_pass": 0.05, "release_prefix": "lipreading-v"}
    r.update(cfg.get("retrain") or {})
    return r


def checkpoint_name(cfg: dict) -> str:
    # predict.checkpoints 와 같은 이름 (영상+음성 / 영상만)
    return f"lipreading_word_olkavs{'_av' if (cfg.get('audio') or {}).get('enabled') else ''}.pt"
