"""teamC 정면돌파형 플러그인: 거리와 무관하게 내 기수를 상대에 두는 정도 (1 - 내 ATA/pi), 0~1.
판 첫 스텝(hp=False)은 0.  텐서 연산만 (CUDA 그래프 안전)."""
import math
import torch


def terms(ctx):
    a1 = ctx.eng["ata"][:, 0] / math.pi
    return torch.where(ctx.hp, 1.0 - a1, ctx.zero)
