"""버티기형 보상 플러그인 -- 원뿔 노출 벌점 + 꼬리 반격 보상 + 교전 유도 + 동시격추 · 무승부 벌.
값은 yaml 가중치(0.002)를 곱하기 전이다.
  expose : 3 km 안에서 상대 ATA(나를 겨누는 각) 가 60 도 안이면 -(1 - ATA_opp/60deg) (매 스텝)
  punish : 2 km 안, 상대 ATA > 90 도(상대가 나를 못 봄) 이면서 내 ATA < 30 도 -> +0.5 (오버슈트 응징 자리)
  engage : 4 km 밖에서 다가가면 +0.5 x 접근속도/300 (도망만 하는 무승부 기계 방지)
  mutual : 동시 격추 스텝 -500 (x0.002 = -1)
  draw   : 체력 같은 시간초과(무승부) 스텝 -500 (x0.002 = -1)  -- 반드시 이겨야 한다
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
    expose = torch.where(hp & (r <= 3000.0), -(1.0 - a2 / cone).clamp(min=0.0), z)
    pun = hp & (r <= 2000.0) & (a2 > math.radians(90.0)) & (a1 < math.radians(30.0))
    engage = torch.where(hp & (r > 4000.0), -0.5 * rdot / 300.0, z)
    bad = ((ctx.outcome == MUTUAL) | (ctx.outcome == TIMEOUT)).to(z.dtype)
    return expose + 0.5 * pun.to(z.dtype) + engage - 500.0 * bad
