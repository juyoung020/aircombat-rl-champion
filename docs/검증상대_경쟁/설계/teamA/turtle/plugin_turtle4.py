"""버티기형 보상 플러그인 4 (2 회차 후반, 3 + 뒤지거나 비기면 시간 압박, 사용자 정의 "무승부가 아니라 버티기" 반영).
yaml 가중치 plugin 1.0 -- 여기 값이 그대로 보상이다.
  expose : 2.5 km 안에서 상대 ATA(나를 겨누는 각) < 45 도면 -0.004 (1 - ATA_opp/45deg) (매 스텝, 30 도 원뿔 안에서 가장 크다)
  edge   : 이번 스텝 내가 넣은 피해 x 가장자리 정도 x (1 + 상대가 나를 못 겨눔)
           가장자리 정도 = clamp((내 리드각 - 10deg) / 20deg, 0, 1)  (원뿔 30 도 경계에 가까울수록 1)
           상대가 못 겨눔 = 상대 ATA > 30 도면 1
  engage : 5 km 밖에서만 다가가면 +0.001 x 접근속도/300 (도망 무승부 방지)
  behind : 60 초가 지난 뒤 내 체력 <= 상대 체력이면 매 스텝 -0.003 (미세 우위를 쌓아 판정승하라)
  bad    : 동시 격추 · 체력 같은 시간초과(무승부) -1
"""
import math
import torch

MUTUAL = 3
TIMEOUT = 4


def terms(ctx):
    hp = ctx.hp
    z = ctx.zero
    r = ctx.eng["r"][:, 0]
    a2 = ctx.eng["ata"][:, 1]
    lead = ctx.eng["ata_lead"][:, 0]
    rdot = ctx.eng["r_dot"][:, 0]
    c45 = math.radians(45.0)
    expose = torch.where(hp & (r <= 2500.0), -0.004 * (1.0 - a2 / c45).clamp(min=0.0), z)
    dmg = torch.where(hp, (ctx.prev_opp_h - ctx.h[:, 1]).clamp(min=0.0), z)
    edge = ((lead - math.radians(10.0)) / math.radians(20.0)).clamp(0.0, 1.0)
    blind = (a2 > math.radians(30.0)).to(z.dtype)
    edge_r = dmg * edge * (1.0 + blind)
    engage = torch.where(hp & (r > 5000.0), -0.001 * rdot / 300.0, z)
    bad = ((ctx.outcome == MUTUAL) | (ctx.outcome == TIMEOUT)).to(z.dtype)
    return expose + edge_r + engage - bad


def init(n, device, dtype):
    return torch.zeros(n, device=device, dtype=dtype)


def reset(state, keep):
    state.mul_(keep)


_terms3 = terms


def terms(ctx):
    st = ctx.state
    st.add_(1.0)
    behind = (st > 1200.0) & ctx.hp & (ctx.h[:, 0] <= ctx.h[:, 1])
    return _terms3(ctx) + torch.where(behind, torch.full_like(ctx.zero, -0.003), ctx.zero)
