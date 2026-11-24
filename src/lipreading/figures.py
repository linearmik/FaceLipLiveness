# ④ 보고서용 그림: 숫자 발화의 입술 ROI 29프레임 몽타주, 립리딩 모델 구조도
# 몽타주는 학습/인증과 똑같이 자른 29프레임(clip_indices + delay_sec)을 보여 주고, 아래에 입 벌림(MAR) 곡선을 붙인다
# 구조도의 출력 크기·파라미터 수는 실제 모델에 입력을 흘려 측정한 값이다
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.common.types import Utterance
from src.lipreading.inputs import clip_indices
from src.lipreading.mar import mar_series
from src.lipreading.report import GRID, INK, INK2, ROMAN, SERIES_COLOR, SURFACE, _setup


def plot_clip_montage(utt: Utterance, digit: int, cfg: dict, path: str | Path, cols: int = 10) -> Path:
    plt = _setup()
    n = cfg["clip_frames"]
    delay = int(round(cfg.get("delay_sec", 0.0) * utt.fps))
    idx = clip_indices(utt, n, delay)
    onset = (utt.meta.get("prompt_onsets_sec") or [0.0])[0]   # 숫자가 화면에 뜬 시각
    t = idx / utt.fps - onset
    rows = int(np.ceil(n / cols))

    fig = plt.figure(figsize=(cols * 1.05, rows * 1.2 + 1.9))
    gs = fig.add_gridspec(rows + 1, cols, height_ratios=[1] * rows + [1.5], hspace=0.35, wspace=0.06)
    for k in range(rows * cols):
        ax = fig.add_subplot(gs[k // cols, k % cols])
        ax.axis("off")
        if k >= n:
            continue
        ax.imshow(utt.roi[idx[k]], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{t[k]:+.2f}s", fontsize=7, color=INK2, pad=2)
        if not utt.valid[idx[k]]:   # 얼굴 추적 실패 프레임 (앞뒤 프레임으로 채운 것)
            ax.add_patch(plt.Rectangle((0, 0), 95, 95, fill=False, ec="#e34948", lw=1.5))

    ax = fig.add_subplot(gs[rows, :])
    mar = mar_series(utt.lip_lm, utt.valid)
    ax.plot(t, mar[idx], color=SERIES_COLOR["olkavs"], lw=2, marker="o", ms=3)
    if t[0] <= 0 <= t[-1]:   # 클립이 숫자 표시 이전부터 시작할 때만 표시 시각을 긋는다
        ax.axvline(0, color=INK2, lw=1, ls=(0, (4, 3)))
        ax.text(0, ax.get_ylim()[1], " digit shown", fontsize=8, color=INK2, va="top")
    ax.set_xlim(t[0] - 0.02, t[-1] + 0.02)
    ax.set_xlabel("Time after the digit is shown (s)")
    ax.set_ylabel("Mouth aspect ratio")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.tick_params(length=0)
    fig.suptitle(f"Lip ROI, {n} frames of the Korean digit '{ROMAN[digit]}' ({digit})  ·  25 fps, speaker {utt.speaker_id}",
                 x=0.125, ha="left", fontsize=12, color=INK)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def measure_layers(cfg: dict) -> list[dict]:
    # 실제 모델에 (1, 3, T, S, S) 를 흘려 단계별 출력 크기와 파라미터 수를 잰다
    import torch

    from src.lipreading.model import build_model

    m = build_model(cfg, pretrained=False).eval()
    f, T, S = m.frontend, cfg["clip_frames"], cfg["input_size"]
    count = lambda *mods: sum(p.numel() for mod in mods for p in mod.parameters())
    with torch.no_grad():
        x = torch.zeros(1, 3, T, S, S)
        a = f.conv1(x)
        y = a.permute(0, 2, 1, 3, 4).flatten(end_dim=1)
        stages = []
        for name in ("conv2", "conv3", "conv4", "conv5"):
            y = getattr(f, name)(y)
            stages.append(tuple(y.shape[1:]))
        feat = f(x)
        h, _ = m.gru(feat)
    b = cfg["backend"]
    return [
        {"name": "Input", "sub": f"Lip ROI, {T} frames\ngray → 3 channels\nstandardized", "shape": f"3 × {T} × {S} × {S}",
         "params": None, "kind": "io"},
        {"name": "3D-CNN", "sub": "Conv3d 5×7×7 (time × space)\nBN · ReLU · MaxPool",
         "shape": f"64 × {T} × {a.shape[-2]} × {a.shape[-1]}", "params": count(f.conv1), "kind": "pre"},
        {"name": "2D ResNet-18", "sub": "applied per frame\n" + " → ".join(str(s[0]) for s in stages) + " ch\nglobal average pooling",
         "shape": f"{T} × {feat.shape[-1]}", "params": count(f.conv2, f.conv3, f.conv4, f.conv5), "kind": "pre"},
        {"name": "BiGRU", "sub": f"{b['layers']} layers, hidden {b['hidden']}\n× 2 directions\nlip motion over time",
         "shape": f"{T} × {h.shape[-1]}", "params": count(m.gru), "kind": "new"},
        {"name": "Classifier", "sub": "temporal mean → Dropout\n→ Linear", "shape": f"{cfg['num_classes']}",
         "params": count(m.head), "kind": "new"},
        {"name": "Digits 0–9", "sub": "softmax probabilities\nchallenge score = geometric\nmean of target probs", "shape": "10 classes",
         "params": None, "kind": "io"},
    ]


def _fmt_params(n: int | None) -> str:
    if n is None:
        return ""
    return f"{n / 1e6:.1f}M params" if n >= 1e6 else f"{n / 1e3:.0f}K params"


def plot_architecture(cfg: dict, path: str | Path) -> Path:
    plt = _setup()
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

    layers = measure_layers(cfg)
    fill = {"io": "#f1f0ec", "pre": "#dbe9fb", "new": "#fde3d6"}
    edge = {"io": "#b7b5ae", "pre": SERIES_COLOR["olkavs"], "new": SERIES_COLOR["scratch"]}
    w, h, gap = 2.0, 2.3, 0.55
    fig, ax = plt.subplots(figsize=(len(layers) * (w + gap) * 0.95, 4.2))
    for i, L in enumerate(layers):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=fill[L["kind"]], ec=edge[L["kind"]], lw=1.5))
        ax.text(x + w / 2, h - 0.28, L["name"], ha="center", va="center", fontsize=11, color=INK, weight="bold")
        ax.text(x + w / 2, h - 0.95, L["sub"], ha="center", va="center", fontsize=7.5, color=INK2, linespacing=1.4)
        ax.text(x + w / 2, 0.55, L["shape"], ha="center", va="center", fontsize=8.5, color=INK)
        ax.text(x + w / 2, 0.2, _fmt_params(L["params"]), ha="center", va="center", fontsize=7.5, color=INK2)
        if i:
            ax.add_patch(FancyArrowPatch((x - gap + 0.06, h / 2), (x - 0.06, h / 2), arrowstyle="-|>",
                                         mutation_scale=12, color=INK2, lw=1.2))
    # 시각 프런트엔드 묶음 표시
    x0, x1 = 1 * (w + gap), 2 * (w + gap) + w
    ax.plot([x0, x0, x1, x1], [h + 0.15, h + 0.3, h + 0.3, h + 0.15], color=SERIES_COLOR["olkavs"], lw=1.2)
    ax.text((x0 + x1) / 2, h + 0.42, "Visual front-end (pretrained on Korean OLKAVS)", ha="center", fontsize=9,
            color=INK2)
    ax.legend(handles=[Patch(fc=fill["pre"], ec=edge["pre"], label="Pretrained, fine-tuned at a low learning rate"),
                       Patch(fc=fill["new"], ec=edge["new"], label="Trained from scratch on our digit data")],
              loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False, fontsize=9)
    ax.set_xlim(-0.1, len(layers) * (w + gap) - gap + 0.1)
    ax.set_ylim(-0.1, h + 0.7)
    ax.set_aspect("equal")
    ax.axis("off")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
