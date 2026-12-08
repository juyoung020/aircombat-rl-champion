"""본학습 m512 보상 플러그인: 팀 C energy(energy6) 플러그인 + 원뿔 맨 끝 사격 강화.  가중치 파일 plugin: 1.0.

원뿔 = 리드각 30 도 안, 거리 150 ~ 1,500 m.  피해는 1 초 조준 뒤 초당 0.33 으로 각도와 무관하다.
그래서 "어디서 맞혔나" 를 보상으로 가른다.

  원뿔 맨 끝 사격: 이번 스텝 넣은 피해 x 1.0 x edge x (1 + blind)
      edge  = clamp((내 리드각 - 22 도) / 8 도, 0, 1)   -- 22 도 아래는 0, 30 도(원뿔 경계)에서 1
      blind = 상대가 나를 못 겨눔 (상대 ATA > 45 도) 이면 1
      -> 원뿔 경계에서 상대 조준 밖으로 맞히면 피해 보상(0.3)의 약 7 배, 중앙에서 맞히면 0.3 그대로
  초반 40 초 (800 스텝): 5e-4 x clamp((내 속도 - 상대 속도) / 100 kt, -1, 1)          (energy 그대로)
  선회율 우위: 4 km 안에서 2e-4 x clamp((내 최대 선회율 - 상대) / 0.05 rad/s, -1, 1)   (energy 그대로)
  선회율 우위에서 넣은 피해: 이번 스텝 피해 x 0.3 더                                (energy 그대로)
  후반 결판: 80 초(1,600 스텝) 뒤 체력이 앞서지 않으면 스텝마다 -3e-4 (판 합 최대 -0.24)  (energy 3 회차 항)
  무승부 벌점: 결판 안 난 판(체력 같은 시간초과, 동시 격추)에 -0.5  (11-19 추가, h1 헌터 항 --
      벌점 없이 9 시간 돌렸더니 리그 전체가 서로 피해 ace 상대로도 100 판 무승부)

상태: 판마다 스텝 수 (init/reset).  텐서 연산 · 제자리 갱신만 (CUDA 그래프 안전)."""
import math
import torch

EARLY_STEPS = 800.0
W_DV = 5e-4
W_EDGE = 1.0
EDGE_LO = math.radians(22.0)
EDGE_SPAN = math.radians(8.0)
BLIND = math.radians(45.0)
W_TR = 2e-4
W_TR_DMG = 0.3
LATE_STEPS = 1600.0
W_LATE = 3e-4
_NMAX = None
KT = 0.514444
MUTUAL = 3
TIMEOUT = 4
W_DRAW = 0.5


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
    edge = ((ctx.eng["ata_lead"][:, 0] - EDGE_LO) / EDGE_SPAN).clamp(0.0, 1.0)
    blind = (ctx.eng["ata"][:, 1] > BLIND).to(ctx.zero.dtype)
    r_edge = dmg * W_EDGE * edge * (1.0 + blind)
    v = torch.sqrt((ctx.S[:, :, 6:9] ** 2).sum(-1)).clamp_min(1.0)
    nm = _NMAX((v / KT).reshape(-1), (ctx.S[:, :, 2] / 0.3048).reshape(-1)).reshape(-1, 2)
    om = 9.80665 * torch.sqrt((nm * nm - 1.0).clamp_min(0.0)) / v
    adv = om[:, 0] - om[:, 1]
    near = ctx.hp & (ctx.eng["r"][:, 0] <= 4000.0)
    r_tr = torch.where(near, (adv / 0.05).clamp(-1.0, 1.0) * W_TR, ctx.zero)
    r_trd = torch.where(adv > 0.0, dmg * W_TR_DMG, ctx.zero)
    late = ctx.hp & (t >= LATE_STEPS) & (ctx.h[:, 0] <= ctx.h[:, 1])
    r_late = torch.where(late, -W_LATE * torch.ones_like(ctx.zero), ctx.zero)
    oc = ctx.outcome
    r_draw = -W_DRAW * ((oc == MUTUAL) | (oc == TIMEOUT)).to(ctx.zero.dtype)
    t.add_(1.0)
    return r_dv + r_edge + r_tr + r_trd + r_late + r_draw
