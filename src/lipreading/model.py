# ④ 립리딩 네트워크: OLKAVS 시각 프런트엔드 (+ OLKAVS 오디오 프런트엔드) + BiGRU + 선형 분류기
# 입력: 영상 (B, 3, T, S, S) float (inputs.to_olkavs_tensor), 음성 (B, 1, N) 14.4 kHz (audio.to_audio_tensor, 선택)
# 출력: (B, num_classes) logits (단어 8 + "그 외"). 설정은 configs/lipreading.yaml (audio.enabled 로 음성 사용 여부)
#
# 음성이 없을 때(통합 인증이 음성을 넘기지 않음, 음성 없는 기존 녹화)도 동작해야 하므로
# 음성 특징 자리를 0 으로 채운다. 학습 때 음성을 일부러 지우는 modality dropout 으로 이 상황을 미리 익힌다.
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from src.common.config import ROOT
from src.lipreading.audio import AudioFrontend, load_olkavs_audio_frontend
from src.lipreading.frontend import VisualFrontend, load_olkavs_frontend


class LipWordNet(nn.Module):
    def __init__(self, frontend: nn.Module, front_dim: int = 512, hidden: int = 256, layers: int = 2,
                 dropout: float = 0.3, num_classes: int = 9, audio_frontend: nn.Module | None = None,
                 audio_dim: int = 512, audio_dropout: float = 0.0, visual_dropout: float = 0.0):
        super().__init__()
        self.frontend = frontend
        self.audio_frontend = audio_frontend
        self.audio_dim = audio_dim if audio_frontend is not None else 0
        self.audio_dropout, self.visual_dropout = audio_dropout, visual_dropout
        self.gru = nn.GRU(front_dim + self.audio_dim, hidden, layers, batch_first=True, bidirectional=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, num_classes))

    @property
    def uses_audio(self) -> bool:
        return self.audio_frontend is not None

    def frontends(self) -> list[nn.Module]:
        return [m for m in (self.frontend, self.audio_frontend) if m is not None]

    def forward(self, x: torch.Tensor, audio: torch.Tensor | None = None,
                has_audio: torch.Tensor | None = None) -> torch.Tensor:
        v = self.frontend(x)                                      # (B, T, 512)
        if not self.uses_audio:
            h, _ = self.gru(v)
            return self.head(h.mean(dim=1))
        b, t = v.shape[:2]
        keep_a = torch.zeros(b, device=v.device) if audio is None else (
            torch.ones(b, device=v.device) if has_audio is None else has_audio.float().to(v.device))
        if audio is None:
            a = v.new_zeros(b, t, self.audio_dim)
        else:
            a = self.audio_frontend(audio)                        # (B, L, 512), 30 fps
            a = F.interpolate(a.transpose(1, 2), size=t, mode="linear", align_corners=False).transpose(1, 2)
        keep_v = torch.ones(b, device=v.device)
        if self.training:
            # 음성이 있는 표본 일부에서 음성을 지우거나(음성 없이도 동작), 드물게 영상을 지운다(음성에만 기대지 않게)
            drop_a = (torch.rand(b, device=v.device) < self.audio_dropout) & (keep_a > 0)
            keep_a = keep_a * (~drop_a).float()
            drop_v = (torch.rand(b, device=v.device) < self.visual_dropout) & (keep_a > 0)
            keep_v = keep_v * (~drop_v).float()
        z = torch.cat([v * keep_v[:, None, None], a * keep_a[:, None, None]], dim=-1)
        h, _ = self.gru(z)
        return self.head(h.mean(dim=1))


def build_model(cfg: dict, pretrained: bool = True, device: str = "cpu") -> LipWordNet:
    # pretrained=True 이면 OLKAVS 가중치(시각, 음성)를 불러오고, False 면 무작위 초기화 (체크포인트 복원 시)
    path = ROOT / cfg["pretrained"]["path"]
    ac = cfg.get("audio", {})
    use_audio = bool(ac.get("enabled", False))
    if pretrained:
        if not path.exists():
            raise FileNotFoundError(f"OLKAVS 가중치가 없습니다: {path}")
        frontend = load_olkavs_frontend(path, device)
        audio_fe = None
        if use_audio:
            apath = ROOT / ac["path"]
            if not apath.exists():
                raise FileNotFoundError(f"OLKAVS 음성 가중치가 없습니다: {apath}")
            audio_fe = load_olkavs_audio_frontend(apath, device)
    else:
        frontend = VisualFrontend(out_dim=cfg["pretrained"]["front_dim"])
        audio_fe = AudioFrontend() if use_audio else None
    b = cfg["backend"]
    model = LipWordNet(frontend, cfg["pretrained"]["front_dim"], b["hidden"], b["layers"], b["dropout"],
                        cfg["num_classes"], audio_fe, audio_dropout=ac.get("modality_dropout", 0.0),
                        visual_dropout=ac.get("visual_dropout", 0.0))
    return model.to(device)


def set_frontend_trainable(model: LipWordNet, trainable: bool) -> None:
    # 시각/음성 프런트엔드 고정 여부. 고정할 때는 BatchNorm 통계도 바뀌지 않게 eval 로 둔다 (train() 호출 뒤에 다시 불러야 함)
    for fe in model.frontends():
        for p in fe.parameters():
            p.requires_grad = trainable
        fe.train(trainable and model.training)


def save_checkpoint(path: str | Path, model: LipWordNet, cfg: dict, meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "cfg": cfg, "meta": meta or {}}, path)


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[LipWordNet, dict]:
    # 우리가 저장한 체크포인트(텐서 + dict/list/str/숫자)만 읽으므로 weights_only=True 로 충분하다
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ckpt["cfg"], pretrained=False, device=device)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt["cfg"]


def resolve_device(name: str = "auto") -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name
