"""돌격형 보상 플러그인 -- 격추 보너스 + 동시격추 벌 + 근접 압박.
terms(ctx) -> (B,) : 가중치 곱하기 전 값.
  kill_bonus : 상대 체력을 0 으로 만든 격추(KILL & 상대 체력 0)면 +1 (시간초과 판정승과 구분)
  mutual     : 동시 격추면 -1 (맞교환은 허용하되 같이 죽는 건 이긴 게 아니다)
  press      : 3 km 안에서 내가 상대를 겨누는 정도 (1 - ATA/pi)^2 x 0.001 (매 스텝, 붙어서 계속 노리기)
"""
import math
import torch

KILL = 1
MUTUAL = 3


def terms(ctx):
    hp = ctx.hp
    z = ctx.zero
    one = torch.ones_like(z)
    kill = (ctx.outcome == KILL) & (ctx.h[:, 1] <= 1e-6)
    mutual = ctx.outcome == MUTUAL
    r = ctx.eng["r"][:, 0]
    a1 = ctx.eng["ata"][:, 0] / math.pi
    press = torch.where(hp & (r <= 3000.0), (1.0 - a1) * (1.0 - a1) * 0.001, z)
    return torch.where(kill, one, torch.where(mutual, -one, z)) + press
