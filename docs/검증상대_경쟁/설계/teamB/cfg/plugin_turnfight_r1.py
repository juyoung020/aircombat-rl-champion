"""선회전형 보상 플러그인 (팀 B).  가중치 곱하기 전 값, 스텝마다.

4 km 안에서: (1) 상대 꼬리 쪽에 붙어 기수를 겨누는 정도 (2) 선회율 (3) 코너 속도(약 480 kt) 근처 유지.
멀어지면(3 km 밖으로 멀어지는 중) 벌점 -- 연장해서 빠지지 않고 붙어 돈다.
고도 띠 근처(400 ft 넘게 벗어남)는 큰 벌점.
"""
import math
import torch

FT = 0.3048
KT = 0.514444
DT = 0.05
W_MAX = 0.22          # 20,000 ft 480 kt 근처 최대 선회율 [rad/s] 근사


def init(n, device, dtype):
    return dict(psi=torch.zeros(n, device=device, dtype=dtype))


def reset(state, keep):
    state["psi"].mul_(keep)


def terms(ctx):
    S, eng, hp, zero = ctx.S, ctx.eng, ctx.hp, ctx.zero
    st = ctx.state
    r = eng["r"][:, 0]
    rdot = eng["r_dot"][:, 0]
    psi = torch.atan2(S[:, 0, 6], S[:, 0, 7])          # 속도 벡터 방위 (ENU: x 동, y 북)
    d = torch.remainder(psi - st["psi"] + math.pi, 2.0 * math.pi) - math.pi
    w = (d.abs() / DT / W_MAX).clamp(0.0, 1.0)
    st["psi"].copy_(psi)
    near = r < 4000.0
    rear = ((1.0 + torch.cos(eng["ata"][:, 0])) * 0.5) * ((1.0 + torch.cos(eng["aa"][:, 0])) * 0.5)
    v_kt = torch.sqrt((S[:, 0, 6:9] ** 2).sum(-1)) / KT
    corner = -((v_kt - 480.0).abs() / 100.0).clamp(0.0, 1.5)
    fight = 1.0 * rear + 0.5 * w + 0.3 * corner
    sep = -((r - 3000.0) / 3000.0).clamp(0.0, 1.0) * (rdot > 0).to(r.dtype)
    dev = (S[:, 0, 2] / FT - 20000.0).abs()
    alt = -((dev - 400.0) / 600.0).clamp(min=0.0)
    return torch.where(hp, torch.where(near, fight, zero) + sep + 5.0 * alt, zero)
