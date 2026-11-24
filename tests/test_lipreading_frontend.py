import pytest
import torch

from src.common.config import ROOT, load_config
from src.lipreading.frontend import VisualFrontend, load_olkavs_frontend

WEIGHTS = ROOT / "models" / "olkavs" / "multiview_lip.pt"


@pytest.mark.parametrize("size", [96, 224])
def test_forward_shape(size):
    out = VisualFrontend().eval()(torch.zeros(1, 3, 29, size, size))
    assert out.shape == (1, 29, 512)


def test_variable_length_and_batch():
    # 시간 길이는 프레임 수를 그대로 유지하고, 배치 크기와 무관하게 동작해야 한다
    m = VisualFrontend().eval()
    x = torch.randn(1, 3, 12, 96, 96)
    with torch.no_grad():
        assert m(x).shape == (1, 12, 512)
        assert m(torch.cat([x, x], 0)).shape == (2, 12, 512)


def test_pretrained_path_in_config():
    assert load_config("lipreading")["pretrained"]["path"].startswith("models/olkavs/")


@pytest.mark.skipif(not WEIGHTS.exists(), reason="models/olkavs/multiview_lip.pt 가 없음 (git 제외 파일)")
def test_load_real_weights_strict():
    m = load_olkavs_frontend(WEIGHTS)
    with torch.no_grad():
        out = m(torch.randn(1, 3, 29, 96, 96))
    assert out.shape == (1, 29, 512)
    assert torch.isfinite(out).all()
