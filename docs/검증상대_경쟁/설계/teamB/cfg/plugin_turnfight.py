"""선회전형 보상 플러그인 v2 (팀 B, 회차 2 후반~).  가중치 1.0 으로 켜고 눈금은 여기서 정한다.

1) 꼬리 쪽 피해만 크게: 이번 스텝 준 피해 x (1+cos AA)/2  (정면 0, 측면 0.5, 꼬리 1) x 3
2) 합류(2.5 km 안) 뒤 떨어지면 벌점: -0.002 x clamp((r-2.5 km)/2.5 km, 0, 1)  -- 빠졌다 다시 정면 진입 금지
3) 4 km 안 근접전 모양 0.001 x (꼬리 위치·겨눔 + 0.5 선회율 + 0.3 코너 속도 480 kt)
4) 고도 400 ft 넘게 벗어나면 0.005 x 벌점
"""
import math
import torch

FT = 0.3048
KT = 0.514444
DT = 0.05
W_MAX = 0.22


def init(n, device, dtype):
    return dict(psi=torch.zeros(n, device=device, dtype=dtype),
                merged=torch.zeros(n, device=device, dtype=dtype))


def reset(state, keep):
    state["psi"].mul_(keep)
    state["merged"].mul_(keep)


def terms(ctx):
    S, h, eng, hp, zero = ctx.S, ctx.h, ctx.eng, ctx.hp, ctx.zero
    st = ctx.state
    r = eng["r"][:, 0]
    psi = torch.atan2(S[:, 0, 6], S[:, 0, 7])
    d = torch.remainder(psi - st["psi"] + math.pi, 2.0 * math.pi) - math.pi
    w = (d.abs() / DT / W_MAX).clamp(0.0, 1.0)
    st["psi"].copy_(psi)
    st["merged"].copy_(torch.maximum(st["merged"], (r < 2500.0).to(r.dtype)))
    cos_aa = torch.cos(eng["aa"][:, 0])
    rear_fac = (1.0 + cos_aa) * 0.5
    dealt = (ctx.prev_opp_h - h[:, 1]).clamp(min=0.0)
    tail_dmg = 3.0 * dealt * rear_fac
    rear = ((1.0 + torch.cos(eng["ata"][:, 0])) * 0.5) * rear_fac
    v_kt = torch.sqrt((S[:, 0, 6:9] ** 2).sum(-1)) / KT
    corner = -((v_kt - 480.0).abs() / 100.0).clamp(0.0, 1.5)
    fight = torch.where(r < 4000.0, 0.001 * (rear + 0.5 * w + 0.3 * corner), zero)
    sep = -0.002 * st["merged"] * ((r - 2500.0) / 2500.0).clamp(0.0, 1.0)
    dev = (S[:, 0, 2] / FT - 20000.0).abs()
    alt = -0.005 * ((dev - 400.0) / 600.0).clamp(min=0.0)
    return torch.where(hp, tail_dmg + fight + sep + alt, zero)
