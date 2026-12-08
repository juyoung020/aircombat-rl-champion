"""정책이 '남은 시간' 칸 (t_remaining) 에 얼마나 기대나 (12-01 사용자 "시간을 외운 것 같다, 스테이트에서 타임을 얼마나 참조하는지").

    python time_dependence.py <제출 폴더 (policy_net.zip)> <관측 .pt (x: N x 108)> [표본 수]

1. 같은 관측에서 t_remaining 만 0 · 0.25 · 0.5 · 0.75 · 1 로 바꿔 넣고 결정론 행동 (기수 argmax · 속도 확률 평균 칸) 이 바뀌는 비율
2. 대조: 다른 칸을 한 개씩 표본끼리 섞었을 때 (그 칸의 정보만 지운 것) 기수 행동이 바뀌는 비율 -- 108 칸 중 t_remaining 의 순위
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import my_observation_v11 as V  # noqa: E402


def load(folder: Path):
    with np.load(folder / "policy_net.zip", allow_pickle=False) as z:
        t = {k: torch.from_numpy(np.array(z[k])) for k in z.files}
    return t


def forward(t, x):
    z = ((x - t["shift"]) * t["scale"]).clamp(-float(t["clip"]), float(t["clip"]))
    h = torch.where(t["keep"].bool(), z, torch.zeros_like(z))
    n = int(t["n_hidden"])
    for i in range(n):
        y = torch.nn.functional.linear(h, t[f"w{i}"], t[f"b{i}"])
        if "lnw0" in t:
            y = torch.nn.functional.silu(torch.nn.functional.layer_norm(y, (y.shape[-1],), t[f"lnw{i}"], t[f"lnb{i}"], 1e-5))
            h = y if i == 0 else h + y
        else:
            h = torch.tanh(y)
    return torch.nn.functional.linear(h, t["wa"], t["ba"])


def decide(t, x):
    """(기수 칸, 속도 값 kt) -- 제출 policy.py 와 같은 결정론."""
    z = forward(t, x)
    nh, nv = (int(v) for v in t["act_factor"])
    tab = t["act_table"].float()
    V_ = tab[:nv, 1]
    pv = torch.softmax(z[:, nh:nh + nv], -1)
    ev = (pv * V_).sum(-1)
    jv = (ev[:, None] - V_[None, :]).abs().argmin(-1)
    return z[:, :nh].argmax(-1), V_[jv] * 20.0, z


@torch.no_grad()
def main():
    folder, obs = Path(sys.argv[1]), Path(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
    t = load(folder)
    X = torch.load(obs, map_location="cpu")["x"].float()
    D = t["shift"].numel()
    if X.shape[1] < D:                      # 제출 입력 = 관측 108 칸 + 가치망 특권 14 칸 (keep 으로 0) -- 뒤를 0 으로
        X = torch.cat([X, torch.zeros(X.shape[0], D - X.shape[1])], 1)
    g = torch.Generator().manual_seed(0)
    X = X[torch.randperm(X.shape[0], generator=g)[:n]]
    it = V.NAMES.index("t_remaining")
    h0, v0, _ = decide(t, X)
    tr = X[:, it]
    print(f"표본 {n:,}  t_remaining 분포: 평균 {tr.mean():.2f}  0.9 넘음 {(tr > 0.9).float().mean():.0%}  0.1 아래 {(tr < 0.1).float().mean():.0%}")
    print("1) t_remaining 만 바꿔 넣었을 때 결정론 행동이 바뀌는 비율 (기수 칸 · 속도 2 kt 넘게):")
    for val in (1.0, 0.75, 0.5, 0.25, 0.0):
        Y = X.clone()
        Y[:, it] = val
        h1, v1, _ = decide(t, Y)
        dh = (h1 != h0).float().mean().item()
        dv = ((v1 - v0).abs() > 2.0).float().mean().item()
        big = ((h1 - h0).abs() >= 20).float().mean().item()          # 기수 10 도 넘게 (0.5 도 칸 20 개)
        print(f"   t_remaining = {val:4.2f} ({val * 120:5.1f} 초 남음):  기수 바뀜 {dh:5.1%} (10 도 넘게 {big:5.1%}) · 속도 바뀜 {dv:5.1%}")
    # 2) 칸마다 섞기 -- 그 칸만 다른 표본 값으로
    rows = []
    for j in range(len(V.NAMES)):
        Y = X.clone()
        Y[:, j] = X[torch.randperm(n, generator=g), j]
        h1, v1, _ = decide(t, Y)
        rows.append((float((h1 != h0).float().mean()), float(((v1 - v0).abs() > 2.0).float().mean()), V.NAMES[j]))
    rows.sort(reverse=True)
    rank = [r[2] for r in rows].index("t_remaining") + 1
    print(f"2) 칸마다 표본끼리 섞기 -- 기수 행동이 바뀌는 비율 순위 (108 칸 중 t_remaining {rank} 위):")
    for i, (dh, dv, nm) in enumerate(rows[:15]):
        print(f"   {i + 1:3d}. {nm:22s} 기수 {dh:5.1%} · 속도 {dv:5.1%}")
    r = rows[rank - 1]
    print(f"   ... {rank:3d}. {r[2]:22s} 기수 {r[0]:5.1%} · 속도 {r[1]:5.1%}")


if __name__ == "__main__":
    main()
