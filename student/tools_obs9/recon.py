"""빠진 정보 찾기 -- 판 9 입력으로 판 8 의 칸 하나하나를 되살릴 수 있는지 잰다 (CPU).

    python student/tools_obs9/recon.py [--exp v9] [--top 40]

판 9 칸 -> 판 8 정책 입력 420 칸 (정규화) 을 MLP [512, 512] 하나로 한꺼번에 회귀하고, hold-out 판에서 칸별
R^2 를 낸다.  R^2 가 낮은 판 8 칸 = 판 9 에서 되살릴 수 없는 정보다.  정책 의존도 (`obs_importance_438_all.csv`
의 행동 바뀜 %) 를 옆에 붙여, 잃은 것 중 정책이 많이 쓰던 것을 위로 올린다.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import distill as D  # noqa: E402

IMP = r"C:\aircombat-ab\hunt\x512\obs_importance_438_all.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=D.DEF_NPZ)
    ap.add_argument("--exp", default="v9")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    sys.path.insert(0, D.ROOT)
    sys.path.insert(0, D.STUDENT)
    import my_observation_v9 as V9

    d = D.load(args.npz)
    test = D.split(d)
    X, _ = D.columns(args.exp, d, V9)
    keep = np.where(d["keep"].astype(bool))[0]
    Y = d["x8"][:, keep]
    imp = {}
    if os.path.exists(IMP):
        for r in list(csv.reader(open(IMP, encoding="utf-8-sig")))[1:]:
            imp[int(r[0])] = (r[1], r[2], float(r[4]))

    def norm(a, ref):
        mu, sd = ref.mean(0), ref.std(0)
        return torch.as_tensor(np.clip((a - mu) / np.where(sd < 1e-6, 1.0, sd), -10, 10), dtype=torch.float32)

    xt, xv = norm(X[~test], X[~test]), norm(X[test], X[~test])
    yt, yv = norm(Y[~test], Y[~test]), norm(Y[test], Y[~test])
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 512), torch.nn.Tanh(), torch.nn.Linear(512, 512),
                              torch.nn.Tanh(), torch.nn.Linear(512, Y.shape[1]))
    n, batch = len(xt), 2048
    steps = args.epochs * (n // batch)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps, pct_start=0.1)
    rng = np.random.default_rng(0)
    for ep in range(args.epochs):
        perm = torch.as_tensor(rng.permutation(n))
        for i in range(n // batch):
            j = perm[i * batch:(i + 1) * batch]
            loss = ((net(xt[j]) - yt[j]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    with torch.no_grad():
        err = ((net(xv) - yv) ** 2).mean(0).numpy()
    r2 = 1.0 - err / np.maximum(yv.var(0).numpy(), 1e-6)
    rows = [(float(r2[k]), int(j), *imp.get(int(j), (f"v8_{j}", "?", 0.0))) for k, j in enumerate(keep)]
    print(f"입력 {args.exp} ({X.shape[1]} 칸) -> 판 8 의 420 칸.  hold-out R^2: 중앙 {np.median(r2):.3f}, "
          f"0.9 이상 {int((r2 >= 0.9).sum())} 칸, 0.5 미만 {int((r2 < 0.5).sum())} 칸")
    blk = {}
    for r, j, name, b, im in rows:
        blk.setdefault(b, []).append(r)
    for b, v in blk.items():
        print(f"  {b:10s} {len(v):3d} 칸  R^2 평균 {np.mean(v):.3f}  최저 {np.min(v):.3f}")
    rows.sort(key=lambda t: (1.0 - max(t[0], 0.0)) * t[4], reverse=True)
    print(f"\n잃은 정도 x 정책 의존도 가 큰 순 (위 {args.top})")
    print(f"{'판 8 칸':>6s} {'이름':28s} {'묶음':10s} {'R^2':>6s} {'행동 바뀜 %':>10s}")
    for r, j, name, b, im in rows[:args.top]:
        print(f"{j:6d} {name:28s} {b:10s} {r:6.3f} {im:10.2f}")


if __name__ == "__main__":
    main()
