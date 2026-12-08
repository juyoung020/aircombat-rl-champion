"""teamC 에너지형 플러그인 (2 회차, 새 정의).  가중치 파일에서 plugin: 1.0, 눈금은 여기서.

  초반 40 초 (800 스텝): 5e-4 x clamp((내 속도 - 상대 속도) / 100 kt, -1, 1)
  원뿔 끝 사격: 이번 스텝 넣은 피해 x 0.6, (거리 > 700 m 또는 내 ATA > 15 도 = 원뿔 가장자리) 그리고 상대의 나에 대한 ATA > 45 도일 때만

  선회율 우위 (정의 2): 거리 4 km 안에서 2e-4 x clamp((내 최대 선회율 - 상대 최대 선회율) / 0.05 rad/s, -1, 1)
    최대 선회율 = g sqrt(n_max^2 - 1) / v, n_max = `gpu/autopilot.NMaxTable` (vec._fill_env 와 같은 식)
  선회율 우위에서 넣은 피해: 이번 스텝 피해 x 0.3 더

  후반 결판 (3 회차): 80 초(1,600 스텝) 뒤 체력이 앞서지 않으면 스텝마다 -3e-4 (판 합 최대 -0.24)
    -- 에너지를 아끼다 후반에 확 들어가 결판을 내게 한다 (ace 무승부 대책, 시간초과 체력 판정과 같은 방향)

상태: 판마다 스텝 수 (init/reset).  텐서 연산 · 제자리 갱신만 (CUDA 그래프 안전)."""
import math
import torch

EARLY_STEPS = 800.0
W_DV = 5e-4
W_EDGE = 0.6
W_TR = 2e-4
W_TR_DMG = 0.3
LATE_STEPS = 1600.0
W_LATE = 3e-4
_NMAX = None
KT = 0.514444


def init(n, device, dtype):
    global _NMAX
    import autopilot
    _NMAX = autopilot.NMaxTable(device, dtype)
    return torch.zeros(n, device=device, dtype=dtype)


def reset(state, keep):
    state.mul_(keep)


def terms(ctx):
    t = ctx.state
    v_me = torch.sqrt((ctx.S[:, 0, 6:9] ** 2).sum(-1)) / KT
    v_op = torch.sqrt((ctx.S[:, 1, 6:9] ** 2).sum(-1)) / KT
    early = (t < EARLY_STEPS) & ctx.hp
    r_dv = torch.where(early, ((v_me - v_op) / 100.0).clamp(-1.0, 1.0) * W_DV, ctx.zero)
    dmg = torch.where(ctx.hp, (ctx.prev_opp_h - ctx.h[:, 1]).clamp(min=0.0), ctx.zero)
    edge = ((ctx.eng["r"][:, 0] > 700.0) | (ctx.eng["ata"][:, 0] > math.radians(15.0))) & (ctx.eng["ata"][:, 1] > math.radians(45.0))
    r_edge = torch.where(edge, dmg * W_EDGE, ctx.zero)
    v = torch.sqrt((ctx.S[:, :, 6:9] ** 2).sum(-1)).clamp_min(1.0)
    nm = _NMAX((v / KT).reshape(-1), (ctx.S[:, :, 2] / 0.3048).reshape(-1)).reshape(-1, 2)
    om = 9.80665 * torch.sqrt((nm * nm - 1.0).clamp_min(0.0)) / v
    adv = om[:, 0] - om[:, 1]
    near = ctx.hp & (ctx.eng["r"][:, 0] <= 4000.0)
    r_tr = torch.where(near, (adv / 0.05).clamp(-1.0, 1.0) * W_TR, ctx.zero)
    r_trd = torch.where(adv > 0.0, dmg * W_TR_DMG, ctx.zero)
    late = ctx.hp & (t >= LATE_STEPS) & (ctx.h[:, 0] <= ctx.h[:, 1])
    r_late = torch.where(late, -W_LATE * torch.ones_like(ctx.zero), ctx.zero)
    t.add_(1.0)
    return r_dv + r_edge + r_tr + r_trd + r_late
