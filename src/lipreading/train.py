# ④ 립리딩 학습 루프: 시드 고정, 화자 단위 평가, 체크포인트와 설정을 함께 저장
# 1단계(freeze_epochs): 프런트엔드 고정, BiGRU/분류기만 학습 -> 2단계: 프런트엔드를 낮은 학습률로 함께 미세조정
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.challenge.vocab import load_vocab
from src.common.config import ROOT, load_config, set_seed
from src.data import build_index, split_by_speaker
from src.lipreading.dataset import WordClipDataset, WordSample, load_samples
from src.lipreading.evaluate import accuracy, confusing_pairs, confusion_matrix
from src.lipreading.model import (LipWordNet, build_model, resolve_device, save_checkpoint,
                                  set_frontend_trainable)


def _optimizer(model: LipWordNet, cfg: dict, with_frontend: bool) -> torch.optim.Optimizer:
    t = cfg["train"]
    groups = [{"params": list(model.gru.parameters()) + list(model.head.parameters()), "lr": t["lr"]}]
    if with_frontend:
        fe = [p for m in model.frontends() for p in m.parameters()]
        groups.append({"params": fe, "lr": t["lr"] * t["frontend_lr_scale"]})
    return torch.optim.AdamW(groups, weight_decay=t["weight_decay"])


def _forward(model: LipWordNet, x, a, has_a, device: str) -> torch.Tensor:
    # 음성을 쓰는 모델이면 음성과 "음성 있음" 표시를 함께 넘긴다
    if model.uses_audio:
        return model(x.to(device), a.to(device), has_a.to(device))
    return model(x.to(device))


@torch.no_grad()
def predict_samples(model: LipWordNet, samples: list[WordSample], cfg: dict, device: str) -> np.ndarray:
    # (N, num_classes) 소프트맥스 확률
    model.eval()
    loader = DataLoader(WordClipDataset(samples, False, cfg), batch_size=cfg["train"]["batch_size"])
    out = [torch.softmax(_forward(model, x, a, has_a, device), dim=1).cpu() for x, a, has_a, _ in loader]
    return torch.cat(out).numpy() if out else np.zeros((0, cfg["num_classes"]))


def fit(train: list[WordSample], val: list[WordSample], cfg: dict, device: str = "cpu",
        pretrained: bool = True, log=print) -> tuple[LipWordNet, list[dict]]:
    # val 이 있으면 val 정확도가 가장 높은 epoch 의 가중치를 돌려준다, 없으면 마지막 epoch
    t = cfg["train"]
    model = build_model(cfg, pretrained=pretrained, device=device)
    loader = DataLoader(WordClipDataset(train, True, cfg, seed=cfg["seed"]), batch_size=t["batch_size"],
                        shuffle=True, drop_last=len(train) > t["batch_size"])
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=t.get("label_smoothing", 0.0))
    history, best, best_acc = [], None, -1.0
    opt = _optimizer(model, cfg, with_frontend=t["freeze_epochs"] <= 0)
    for epoch in range(t["epochs"]):
        unfreeze = epoch >= t["freeze_epochs"]
        if epoch == t["freeze_epochs"] and epoch > 0:
            opt = _optimizer(model, cfg, with_frontend=True)
        model.train()
        set_frontend_trainable(model, unfreeze)
        t0, total, n = time.time(), 0.0, 0
        for x, a, has_a, y in loader:
            y = y.to(device)
            opt.zero_grad()
            loss = loss_fn(_forward(model, x, a, has_a, device), y)
            loss.backward()
            opt.step()
            total, n = total + loss.item() * len(y), n + len(y)
        rec = {"epoch": epoch + 1, "loss": total / max(n, 1), "frontend": "train" if unfreeze else "frozen",
               "sec": round(time.time() - t0, 1)}
        if val:
            probs = predict_samples(model, val, cfg, device)
            rec["val_acc"] = accuracy([s.label for s in val], probs.argmax(1))
            if rec["val_acc"] > best_acc:
                best_acc, best = rec["val_acc"], copy.deepcopy(model.state_dict())
        history.append(rec)
        log(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
    if best is not None:
        model.load_state_dict(best)
    return model.eval(), history


def _report(samples: list[WordSample], probs: np.ndarray, cfg: dict) -> dict:
    y = np.array([s.label for s in samples])
    pred = probs.argmax(1)
    cm = confusion_matrix(y, pred, cfg["num_classes"])
    other = cfg["num_classes"] - 1
    words = y != other
    # 챌린지에서 함께 내지 않을 쌍 후보는 단어끼리만 (마지막 행/열 "그 외" 제외)
    # 주의: 잘라낸 행렬의 행 합을 샘플 수로 쓰므로 "그 외"로 예측된 샘플이 분모에서 빠져 혼동률이 실제보다 높게 나온다
    return {"n": int(len(y)), "acc": accuracy(y, pred),
            "word_acc": accuracy(y[words], pred[words]),
            # 다른 말을 했을 때 챌린지 단어로 잘못 받아들인 비율 / 챌린지 단어를 "그 외"로 놓친 비율
            "other_as_word": float((pred[~words] != other).mean()) if (~words).any() else None,
            "word_as_other": float((pred[words] == other).mean()) if words.any() else None,
            "per_class": {int(c): float((pred[y == c] == c).mean()) for c in sorted(set(y.tolist()))},
            "confusion": cm.tolist(), "confusing_pairs": confusing_pairs(cm[:other, :other], cfg["confusion_pair_rate"])}


def train(cfg: dict | None = None, data: str | Path | None = None, pretrained: bool = True,
          log=print, raw: str | Path | None = None) -> dict:
    # split.mode = loso: 화자 하나씩 빼서 평가 후, 전체 화자로 최종 모델 학습
    # split.mode = speaker: train/val/test 화자 분리, val 로 best epoch 선택, test 로 최종 평가
    cfg = cfg or load_config("lipreading")
    set_seed(cfg["seed"])
    device = resolve_device(cfg["train"].get("device", "auto"))
    n_words = len(load_vocab()[0])
    if cfg["num_classes"] != n_words + 1:
        raise ValueError(f"configs/lipreading.yaml num_classes({cfg['num_classes']}) 가 "
                         f"challenge_vocab.yaml 단어 수 + 1({n_words + 1}) 과 다릅니다.")
    records = build_index(data) if data else build_index()
    use_audio = bool(cfg.get("audio", {}).get("enabled", False))
    raw_root = (raw or ROOT / "data/raw") if use_audio else None
    samples, skipped = load_samples(records, cfg["train"]["min_valid"], raw_root,
                                    cfg["train"].get("digits_as_other", False), n_words)
    speakers = sorted({s.speaker_id for s in samples})
    if not samples:
        raise RuntimeError("학습할 단어 발화(word_<번호>_r<회차>.npz, word_other_r<회차>.npz)가 없습니다.")
    n_audio = sum(s.audio is not None for s in samples)
    per_class = np.bincount([s.label for s in samples], minlength=cfg["num_classes"]).tolist()
    log(f"클래스별 클립 수 (단어 0~{n_words - 1}, 그 외) {per_class}")
    log(f"클립 {len(samples)}개 (제외 {skipped}), 화자 {len(speakers)}명 {speakers}, device={device}, "
        f"음성 {'사용' if use_audio else '미사용'} ({n_audio}/{len(samples)}개에 .wav 있음)")

    out_dir = ROOT / cfg["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = ("olkavs" if pretrained else "scratch") + ("_av" if use_audio else "")
    result: dict = {"tag": tag, "speakers": speakers, "mode": cfg["split"]["mode"], "audio": use_audio,
                    "n_audio": n_audio}

    if cfg["split"]["mode"] == "loso" and len(speakers) >= 2:
        probs = np.zeros((len(samples), cfg["num_classes"]))
        for spk in speakers:
            tr = [s for s in samples if s.speaker_id != spk]
            te_idx = [i for i, s in enumerate(samples) if s.speaker_id == spk]
            log(f"\n[LOSO] 평가 화자 {spk}: train {len(tr)} / test {len(te_idx)}")
            # 평가 화자로 epoch 를 고르면 점수가 부풀려지므로 val 없이 마지막 epoch 사용
            model, _ = fit(tr, [], cfg, device, pretrained, log)
            probs[te_idx] = predict_samples(model, [samples[i] for i in te_idx], cfg, device)
        result["eval"] = _report(samples, probs, cfg)
        final, history = fit(samples, [], cfg, device, pretrained, log)
    else:
        if cfg["split"]["mode"] == "loso":
            log("화자가 1명이라 화자 독립 평가를 할 수 없어 speaker 모드로 진행합니다 (평가 없음).")
        split = split_by_speaker(records, cfg["split"]["val_ratio"], cfg["split"]["test_ratio"], cfg["seed"])
        group = {r.speaker_id: k for k, rs in split.items() for r in rs}
        parts = {k: [s for s in samples if group.get(s.speaker_id) == k] for k in ("train", "val", "test")}
        final, history = fit(parts["train"], parts["val"], cfg, device, pretrained, log)
        if parts["test"]:
            result["eval"] = _report(parts["test"], predict_samples(final, parts["test"], cfg, device), cfg)

    result["history"] = history
    ckpt = ROOT / cfg["checkpoint_dir"] / f"lipreading_word_{tag}.pt"
    save_checkpoint(ckpt, final, cfg, {"speakers": speakers, "eval": result.get("eval")})
    result["checkpoint"] = str(ckpt.relative_to(ROOT) if ckpt.is_relative_to(ROOT) else ckpt)
    (out_dir / f"train_{tag}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if "eval" in result:
        e = result["eval"]
        log(f"\n정확도 {e['acc']:.1%} (n={e['n']}), 혼동 쌍 후보 {e['confusing_pairs']}")
    log(f"체크포인트: {ckpt}\n결과: {out_dir / f'train_{tag}.json'}")
    return result
