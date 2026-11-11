# ④ 립리딩 네트워크 정의, 입력 (B, 1, 29, 88, 88) -> 출력 (B, 10) logits. 설정은 configs/lipreading.yaml
from __future__ import annotations


def build_model(cfg: dict):
    raise NotImplementedError("립리딩 모델 구조 (이현진), torch 도입 시 requirements.txt에 추가")
