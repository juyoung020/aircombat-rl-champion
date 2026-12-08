"""버티기형 보상 플러그인 2 회차 -- 방어 신호를 키우고 교전 유도는 먼 거리로만.
값은 yaml 가중치(0.002)를 곱하기 전이다.
  expose : 3 km 안에서 상대 ATA 가 60 도 안이면 -2 (1 - ATA_opp/60deg) (매 스텝, 1 회차의 2 배)
  extend : 4 km 안에서 상대가 나를 45 도 안으로 겨누면 멀어지는 속도 x 0.5/300 (+ = 벌리기, 브레이크 · 익스텐드)
  punish : 2 km 안, 상대 ATA > 90 도 이면서 내 ATA < 30 도 -> +1 (오버슈트 응징 자리, 1 회차의 2 배)
  engage : 5 km 밖에서만 다가가면 +0.5 x 접근속도/300 (도망만 하는 무승부 기계 방지)
  mutual / draw : 동시 격추 · 체력 같은 시간초과 -500 (x0.002 = -1)
"""
import math
import torch

MUTUAL = 3
TIMEOUT = 4


def terms(ctx):
    hp = ctx.hp
    z = ctx.zero
    r = ctx.eng["r"][:, 0]
    a1 = ctx.eng["ata"][:, 0]
    a2 = ctx.eng["ata"][:, 1]
    rdot = ctx.eng["r_dot"][:, 0]
    cone = math.radians(60.0)
    expose = torch.where(hp & (r <= 3000.0), -2.0 * (1.0 - a2 / cone).clamp(min=0.0), z)
    extend = torch.where(hp & (r <= 4000.0) & (a2 < math.radians(45.0)), 0.5 * rdot / 300.0, z)
    pun = hp & (r <= 2000.0) & (a2 > math.radians(90.0)) & (a1 < math.radians(30.0))
    engage = torch.where(hp & (r > 5000.0), -0.5 * rdot / 300.0, z)
    bad = ((ctx.outcome == MUTUAL) | (ctx.outcome == TIMEOUT)).to(z.dtype)
    return expose + extend + pun.to(z.dtype) + engage - 500.0 * bad
