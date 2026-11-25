# ④ OLKAVS 사전학습 시각 프런트엔드 (3D Conv 스템 + 2D ResNet), 프레임마다 512차원 특징을 낸다
# 가중치는 IIP-Sogang/olkavs-avspeech 의 multiview_lip.pt 중 `encoder.front.*` 만 사용한다
# 입력 (B, 3, T, H, W) float, 클립 단위 표준화된 BGR 프레임 -> 출력 (B, T, 512)
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

FRONT_PREFIX = "encoder.front."
UNUSED_PREFIXES = ("bn_relu.",)  # 원본에서도 forward 에서 호출하지 않는 모듈


class ResidualCell2d(nn.Module):
    # 원본과 같은 구조: conv-bn-relu-conv-bn-relu 를 잔차 가지로 두고 합친 뒤 ReLU 는 적용하지 않는다
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, identity: bool = True):
        super().__init__()
        pad = (kernel_size - 1) // 2
        stride = 1 if identity else 2
        self.shortcut = nn.Identity() if identity else nn.Conv2d(in_ch, out_ch, 1, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=pad),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, kernel_size, padding=pad),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x) + self.shortcut(x)


def _stage(in_ch: int, out_ch: int, downsample: bool) -> nn.Sequential:
    return nn.Sequential(
        ResidualCell2d(in_ch, out_ch, identity=not downsample),
        ResidualCell2d(out_ch, out_ch),
    )


class VisualFrontend(nn.Module):
    def __init__(self, n_channels: int = 3, out_dim: int = 512):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv3d(n_channels, 64, kernel_size=(5, 7, 7), stride=(1, 2, 2), padding=(2, 0, 0)),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d((1, 3, 3), (1, 2, 2)),
        )
        self.conv2 = _stage(64, 64, downsample=False)
        self.conv3 = _stage(64, 128, downsample=True)
        self.conv4 = _stage(128, 256, downsample=True)
        self.conv5 = _stage(256, out_dim, downsample=True)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, t = x.shape[:3]
        x = self.conv1(x).permute(0, 2, 1, 3, 4).flatten(end_dim=1)  # (B*T, C, H, W), 프레임별 독립 처리
        x = self.conv5(self.conv4(self.conv3(self.conv2(x))))
        return self.avg_pool(x).view(b, t, -1)


def load_olkavs_frontend(path: str | Path, device: str = "cpu") -> VisualFrontend:
    # weights_only=True: .pt 는 pickle 이라 출처 불명 파일을 일반 모드로 로드하면 코드가 실행될 수 있다
    ckpt = torch.load(path, map_location=device, weights_only=True)
    state = {k[len(FRONT_PREFIX):]: v for k, v in ckpt.items() if k.startswith(FRONT_PREFIX)}
    state = {k: v for k, v in state.items() if not k.startswith(UNUSED_PREFIXES)}
    model = VisualFrontend().to(device)
    model.load_state_dict(state, strict=True)  # 키/shape 가 하나라도 다르면 여기서 실패
    return model.eval()
