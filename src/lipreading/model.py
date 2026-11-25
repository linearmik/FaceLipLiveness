# ④ 립리딩 네트워크: OLKAVS 시각 프런트엔드 + BiGRU + 선형 분류기
# 입력 (B, 3, T, S, S) float (inputs.to_olkavs_tensor) -> 출력 (B, 10) logits. 설정은 configs/lipreading.yaml
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from src.common.config import ROOT
from src.lipreading.frontend import VisualFrontend, load_olkavs_frontend


class LipDigitNet(nn.Module):
    def __init__(self, frontend: nn.Module, front_dim: int = 512, hidden: int = 256, layers: int = 2,
                 dropout: float = 0.3, num_classes: int = 10):
        super().__init__()
        self.frontend = frontend
        self.gru = nn.GRU(front_dim, hidden, layers, batch_first=True, bidirectional=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(self.frontend(x))   # (B, T, 2*hidden)
        return self.head(h.mean(dim=1))     # 시간 평균 후 분류


def build_model(cfg: dict, pretrained: bool = True, device: str = "cpu") -> LipDigitNet:
    # pretrained=True 이고 가중치 파일이 있으면 OLKAVS 프런트엔드를 불러오고, 없으면 무작위 초기화
    path = ROOT / cfg["pretrained"]["path"]
    if pretrained:
        if not path.exists():
            raise FileNotFoundError(f"OLKAVS 가중치가 없습니다: {path}")
        frontend = load_olkavs_frontend(path, device)
    else:
        frontend = VisualFrontend(out_dim=cfg["pretrained"]["front_dim"])
    b = cfg["backend"]
    model = LipDigitNet(frontend, cfg["pretrained"]["front_dim"], b["hidden"], b["layers"], b["dropout"],
                        cfg["num_classes"])
    return model.to(device)


def set_frontend_trainable(model: LipDigitNet, trainable: bool) -> None:
    # 고정할 때는 BatchNorm 통계도 바뀌지 않게 eval 로 둔다 (train() 호출 뒤에 다시 불러야 함)
    for p in model.frontend.parameters():
        p.requires_grad = trainable
    model.frontend.train(trainable and model.training)


def save_checkpoint(path: str | Path, model: LipDigitNet, cfg: dict, meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "cfg": cfg, "meta": meta or {}}, path)


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[LipDigitNet, dict]:
    # 우리가 저장한 체크포인트(텐서 + dict/list/str/숫자)만 읽으므로 weights_only=True 로 충분하다
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ckpt["cfg"], pretrained=False, device=device)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt["cfg"]


def resolve_device(name: str = "auto") -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name
