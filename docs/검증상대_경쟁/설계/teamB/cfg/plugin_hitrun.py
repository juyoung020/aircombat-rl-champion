"""히트앤런 보상 플러그인 (팀 B).  가중치 곱하기 전 값, 스텝마다.

앞설 때(체력 차 >= LEAD): 거리 변화율(멀어지면 +)과 거리 자체(3 km 넘으면 +)를 준다.
상대 원뿔 안(상대 기준 리드각 < 원뿔, 거리 < 2 km)에 있으면 앞서도 도망 보상을 주지 않고 벌점을 준다.
고도 띠 근처(400 ft 넘게 벗어남)는 벌점.  뒤질 때는 거리 줄이기에 +0.5 x clamp(-rdot/250) (회차 3).
"""
import math
import torch

LEAD = 0.03
FT = 0.3048


def terms(ctx):
    S, h, eng, hp, zero = ctx.S, ctx.h, ctx.eng, ctx.hp, ctx.zero
    r = eng["r"][:, 0]
    rdot = eng["r_dot"][:, 0]
    lead = h[:, 0] - h[:, 1]
    ahead = lead >= LEAD
    # 상대가 나를 겨누는 각 (리드각) -- 30 도 원뿔 안 + 2 km 안이면 아직 위험
    opp_cone = (eng["ata_lead"][:, 1] * (180.0 / math.pi) < 35.0) & (r < 2000.0)
    run = (rdot / 250.0).clamp(-1.0, 1.0) + ((r - 3000.0) / 6000.0).clamp(0.0, 1.0)
    run_term = torch.where(ahead & ~opp_cone, run, zero)
    danger = torch.where(ahead & opp_cone, -torch.ones_like(zero), zero)
    # 뒤지면 다시 붙는다 (회차 3): 거리 줄이기에 +
    behind = lead <= -LEAD
    chase = torch.where(behind, 0.5 * (-rdot / 250.0).clamp(-1.0, 1.0), zero)
    dev = (S[:, 0, 2] / FT - 20000.0).abs()
    alt = -((dev - 400.0) / 600.0).clamp(min=0.0)
    return torch.where(hp, run_term + danger + chase + 5.0 * alt, zero)
