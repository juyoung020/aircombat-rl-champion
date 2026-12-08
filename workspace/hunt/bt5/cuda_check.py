"""bt5 배치판: cuda 컴파일 = eager = cpu (무작위 교전 상태 + 방어 · 도주 · 경계 가지가 나오게 흩뿌림)."""
import sys, os, math
sys.path.insert(0, "C:/aircombat-rl-private/student/gpu"); sys.path.insert(1, "C:/aircombat-rl-private/student")
import torch
import script_bots as SB

def rand_S(n, seed):
    g = torch.Generator().manual_seed(seed)
    u = lambda *s: torch.rand(*s, generator=g, dtype=torch.float64)
    S = torch.zeros(n, 2, 9, dtype=torch.float64)
    # 거리 0.2 ~ 8 km, 일부는 경계 가까이 (반경 44 ~ 49 km)
    c = (u(n) < 0.15).double() * (44000 + 5000 * u(n))
    ang = 2 * math.pi * u(n)
    S[:, 0, 0], S[:, 0, 1] = c * torch.sin(ang), c * torch.cos(ang)
    rr, br = 200 + 7800 * u(n), 2 * math.pi * u(n)
    S[:, 1, 0], S[:, 1, 1] = S[:, 0, 0] + rr * torch.sin(br), S[:, 0, 1] + rr * torch.cos(br)
    S[:, :, 2] = (20000 + 1600 * (u(n, 2) - 0.5)) * 0.3048
    S[:, :, 3] = 1.2 * (u(n, 2) - 0.5); S[:, :, 4] = 0.1 * (u(n, 2) - 0.5)
    S[:, :, 5] = 2 * math.pi * u(n, 2) - math.pi
    v = (380 + 260 * u(n, 2)) * 0.514444
    S[:, :, 6], S[:, :, 7] = v * torch.sin(S[:, :, 5]), v * torch.cos(S[:, :, 5])
    S[:, :, 8] = 5 * (u(n, 2) - 0.5)
    return S.float()

n, T = 4096, 400
seqs = [rand_S(n, 1)]
for t in range(1, T):          # 상태를 조금씩 움직여 래치 · 시계가 쌓이게
    S = seqs[-1].clone().double()
    S[:, :, 0] += S[:, :, 6] * 0.05; S[:, :, 1] += S[:, :, 7] * 0.05
    S[:, :, 5] += 0.01 * torch.sin(torch.tensor(t * 0.1)); S[:, :, 6] = S[:, :, 6].clone()
    if t % 100 == 0:
        S = rand_S(n, t)
    seqs.append(S.float())
res = {}
for name, dev, comp in (("cpu", "cpu", "0"), ("eager", "cuda", "0"), ("compiled", "cuda", "1")):
    SB.COMPILE = comp == "1"
    b = SB.make("bt5", n, dev)
    outs, modes = [], []
    Sb = torch.zeros(n, 2, 9, device=dev)
    for t in range(T):
        k = torch.full((n,), (t % 100) + 1, dtype=torch.int64, device=dev)
        Sb.copy_(seqs[t].to(dev))
        outs.append(b.act(Sb[:, 1], Sb[:, 0], k).double().cpu().clone()); modes.append(b.mode.cpu().clone())
    res[name] = (torch.stack(outs), torch.stack(modes))
import my_bt5 as M
ref_o, ref_m = res["cpu"]
print("가지 분포 (cpu):", {M.MODE_NAMES[i]: int((ref_m == i).sum()) for i in range(7)})
for name in ("eager", "compiled"):
    o, m = res[name]
    print(f"{name}: 행동 최대 차 {float((o - ref_o).abs().max()):.3g}  가지 다른 칸 {int((m != ref_m).sum())} / {m.numel():,}")
