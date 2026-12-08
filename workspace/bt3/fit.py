"""기체 응답 모형: 한 스텝 (0.05 s) 뒤의 상태를 맞히는 작은 신경망.  입력 = 지금 상태 + 명령, 출력 = 변화량.
    python fit.py [epochs] [hidden]
상태 (모형 좌표): phi theta p q r v_kt vz nx ny nz off(진행 방향 - 기수) h_ft t   + 따로 psi x y (적분)
"""
import math
import sys

import numpy as np
import torch

sys.path.insert(0, r"C:ircombat-rl-private")
import ap

KT = 0.514444
FT = 0.3048


def unpack(D):
    """관측 15 + 명령 2 + t  ->  모형 상태 dict (배열)."""
    x, y, h, vx, vy, vz, nx, ny, nz, phi, th, psi, p, q, r, d, dv, t = D.T
    v = np.sqrt(vx ** 2 + vy ** 2 + vz ** 2) / KT
    off = np.arctan2(np.sin(np.arctan2(vx, vy) - psi), np.cos(np.arctan2(vx, vy) - psi))
    return dict(phi=phi, th=th, psi=psi, p=p, q=q, r=r, v=v, vz=vz, nx=nx, ny=ny, nz=nz, off=off, h=h / FT, t=t, d=d, dv=dv, x=x, y=y)


def features(S):
    """모형 입력 (N, 17)."""
    d = S["d"]
    ail, dphi, mb, dnz, nzc = ap.controls(S["phi"], S["p"], S["r"], S["v"], S["h"], S["vz"], S["nz"], d)
    return np.stack([np.sin(S["phi"]), np.cos(S["phi"]), S["th"] * 3.0, S["p"], S["q"] * 3.0, S["r"] * 3.0, (S["v"] - 500.0) / 100.0, S["vz"] / 50.0,
                     S["nx"], S["ny"], S["nz"] / 4.0, S["off"] * 5.0, (S["h"] - 20000.0) / 500.0, S["t"] / 100.0,
                     ail, dphi, mb, dnz / 3.0, nzc / 5.0, S["dv"] / 20.0], axis=1).astype(np.float32)


OUT = ("dphi", "dth", "dpsi", "p", "q", "r", "dv", "vz", "nx", "ny", "nz", "off")


def targets(S, i, j):
    w = lambda a: np.arctan2(np.sin(a), np.cos(a))      # noqa: E731
    return np.stack([w(S["phi"][j] - S["phi"][i]), S["th"][j] - S["th"][i], w(S["psi"][j] - S["psi"][i]), S["p"][j], S["q"][j], S["r"][j],
                     S["v"][j] - S["v"][i], S["vz"][j], S["nx"][j], S["ny"][j], S["nz"][j], S["off"][j]], axis=1).astype(np.float32)


def pairs(path):
    z = np.load(path)
    D, lens = z["data"].astype(np.float64), z["lens"]
    S = unpack(D)
    start = np.concatenate([[0], np.cumsum(lens)[:-1]])
    idx = np.concatenate([np.arange(s, s + n - 1) for s, n in zip(start, lens)])
    return S, idx, start, lens


if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    hidden = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    torch.manual_seed(0)
    torch.set_num_threads(12)
    S, idx, _, _ = pairs("d_train.npz")
    X = features(S)[idx]
    Y = targets(S, idx, idx + 1)
    ymu, ysd = Y.mean(0), Y.std(0) + 1e-8
    Xt, Yt = torch.from_numpy(X), torch.from_numpy((Y - ymu) / ysd)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, hidden), torch.nn.SiLU(),
                              torch.nn.Linear(hidden, hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, Y.shape[1]))
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    n = len(Xt)
    steps = epochs * (n // 2048)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    k = 0
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for b in range(0, n - 2047, 2048):
            i = perm[b:b + 2048]
            loss = torch.nn.functional.mse_loss(net(Xt[i]), Yt[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss)
            k += 1
        print(f"에폭 {ep} 손실 {tot / (n // 2048):.5f}", flush=True)
    W = {}
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    for i, m in enumerate(lin):
        W[f"w{i}"] = m.weight.detach().numpy().T.astype(np.float32)
        W[f"b{i}"] = m.bias.detach().numpy().astype(np.float32)
    np.savez_compressed("model.npz", ymu=ymu, ysd=ysd, **W)
    print("저장 model.npz", n, "쌍")
