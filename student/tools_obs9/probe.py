"""엄격한 정보 검사 -- 압축한 입력에서 판 8 의 420 칸을 되살려 **66k 정책 자체**에 넣고 행동이 같은지 본다 (CPU).

    python student/tools_obs9/probe.py --exp v9 pca94 ae94

`distill.py` 는 학생 망이 정답 정책을 얼마나 흉내 내는지 재는데, 학습 판이 72 개뿐이라 묶음 하나를 통째로 빼도
숫자가 거의 안 움직인다 (자료가 모자란 자).  여기는 정답 정책의 가중치를 그대로 쓴다:

    압축 입력 --(MLP [512, 512] 회귀, 학습 판에서 맞춤)--> 판 8 의 420 칸 --> 66k 정책 --> 행동

hold-out 판에서 원래 420 칸을 넣은 행동과 견준다.  정책은 입력 오차에 민감하므로 이 숫자는 **보수적인 하한**이다
(되살린 값의 작은 회귀 오차도 행동을 바꾼다 -- 정보가 없어서가 아니라 회귀가 덜 맞아서일 수 있다).  그래서
같은 칸 수의 학습된 압축과 나란히 본다:

    pcaN   판 8 의 420 칸을 주성분 N 개로 (선형 압축, 선형으로 되살림 -- 회귀 없이 닫힌 식)
    aeN    MLP 오토인코더 420 -> [512] -> N -> [512, 512] -> 420 (학습된 비선형 압축)
    v9...  합성 칸 (`distill.py` 와 같은 표기)

출력: 행동 일치율 (argmax), KL(원래 || 되살린 입력), 420 칸 되살림 R^2 중앙값.

`--oracle 182:202,367:387` 은 판 8 의 그 칸 구간만 되살린 값 대신 **원래 값**을 넣는다 -- 어느 묶음을 잃어서
행동이 갈리는지 가른다 (구간은 `docs/관측_판6.md` 의 칸 번호, 여러 벌이면 `--oracle a:b c:d,e:f` 로 벌마다 한 줄).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import distill as D  # noqa: E402

SUB = os.path.join(D.ROOT, "templates", "project_wvr", "players", "2024130045_JuyoungKim")


class Teacher:
    """제출 `policy.Policy` 의 actor 그대로 (정규화 -> 가림 -> tanh MLP -> logit)."""

    def __init__(self, path: str) -> None:
        with np.load(path, allow_pickle=False) as z:
            t = {k: torch.from_numpy(np.array(z[k])) for k in z.files}
        self.shift, self.scale, self.keep, self.clip = t["shift"], t["scale"], t["keep"].bool(), float(t["clip"])
        self.layers = [(t[f"w{i}"], t[f"b{i}"]) for i in range(int(t["n_hidden"]))]
        self.head = (t["wa"], t["ba"])

    @torch.no_grad()
    def logits(self, x438: torch.Tensor) -> torch.Tensor:
        z = ((x438 - self.shift) * self.scale).clamp(-self.clip, self.clip)
        h = torch.where(self.keep, z, torch.zeros_like(z))
        for w, b in self.layers:
            h = torch.tanh(torch.nn.functional.linear(h, w, b))
        return torch.nn.functional.linear(h, *self.head)


def train_mlp(net, xt, yt, epochs: int, seed: int = 0, lr: float = 1e-3, batch: int = 2048) -> None:
    n = len(xt)
    steps = epochs * (n // batch)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr * 3, total_steps=steps, pct_start=0.1)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        perm = torch.as_tensor(rng.permutation(n))
        for i in range(n // batch):
            j = perm[i * batch:(i + 1) * batch]
            loss = ((net(xt[j]) - yt[j]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=D.DEF_NPZ)
    ap.add_argument("--exp", nargs="+", default=["v9", "pca94", "ae94"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--oracle", nargs="*", default=[])
    args = ap.parse_args()
    torch.set_num_threads(4)
    sys.path.insert(0, D.ROOT)
    sys.path.insert(0, D.STUDENT)
    import my_observation_v9 as V9

    d = D.load(args.npz)
    test = D.split(d)
    T = Teacher(os.path.join(SUB, "policy_net.zip"))
    keep = d["keep"].astype(bool)
    x8 = d["x8"]
    # 되살릴 목표: 정책이 보는 420 칸을 **정책 자신의 정규화**로 (정책이 실제로 받는 눈금에서 오차를 잰다)
    z8 = torch.clamp((torch.as_tensor(x8) - T.shift) * T.scale, -T.clip, T.clip)[:, torch.as_tensor(keep)]
    zt, zv = z8[torch.as_tensor(~test)], z8[torch.as_tensor(test)]
    L0 = T.logits(torch.as_tensor(x8[test]))
    P0, LP0, a0 = torch.softmax(L0, -1), torch.log_softmax(L0, -1), L0.argmax(-1)

    def teacher_on(zhat: torch.Tensor) -> tuple[float, float, float, float]:
        """되살린 (정규화된) 420 칸 -> 정책.  정규화 뒤 값을 바로 몸통에 넣는다."""
        with torch.no_grad():
            h = torch.zeros(len(zhat), len(keep))
            h[:, torch.as_tensor(keep)] = zhat.clamp(-T.clip, T.clip)
            for w, b in T.layers:
                h = torch.tanh(torch.nn.functional.linear(h, w, b))
            L = torch.nn.functional.linear(h, *T.head)
        a = L.argmax(-1)
        kl = (P0 * (LP0 - torch.log_softmax(L, -1))).sum(-1).mean().item()
        r2 = 1.0 - ((zhat - zv) ** 2).mean(0) / zv.var(0).clamp_min(1e-6)
        return ((a == a0).float().mean().item() * 100, ((a // 3) == (a0 // 3)).float().mean().item() * 100,
                kl, float(r2.median()))

    print(f"hold-out {int(test.sum())} 스텝.  원래 입력을 그대로 넣으면 일치 100 %, KL 0.")
    print(f"{'입력':40s} {'칸':>4s} {'일치 %':>7s} {'기수 %':>7s} {'KL':>8s} {'R^2 중앙':>8s}")
    for spec in args.exp:
        t0 = time.time()
        torch.manual_seed(0)
        if spec.startswith("pca"):
            k = int(spec[3:])
            mu = zt.mean(0)
            w, v = np.linalg.eigh(np.cov((zt - mu).numpy().astype(np.float64).T))
            V = torch.as_tensor(v[:, ::-1][:, :k].copy(), dtype=torch.float32)
            zhat = ((zv - mu) @ V) @ V.T + mu
            dim = k
        elif spec.startswith("ae"):
            k = int(spec[2:])
            enc = torch.nn.Sequential(torch.nn.Linear(zt.shape[1], 512), torch.nn.Tanh(), torch.nn.Linear(512, k))
            dec = torch.nn.Sequential(torch.nn.Linear(k, 512), torch.nn.Tanh(), torch.nn.Linear(512, 512),
                                      torch.nn.Tanh(), torch.nn.Linear(512, zt.shape[1]))
            net = torch.nn.Sequential(enc, dec)
            train_mlp(net, zt, zt, args.epochs)
            with torch.no_grad():
                zhat = net(zv)
            dim = k
        else:
            X, _ = D.columns(spec, d, V9)
            mu, sd = X[~test].mean(0), X[~test].std(0)
            sd = np.where(sd < 1e-6, 1.0, sd)
            norm = lambda a: torch.as_tensor(np.clip((a - mu) / sd, -10, 10), dtype=torch.float32)   # noqa: E731
            xt, xv = norm(X[~test]), norm(X[test])
            net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 512), torch.nn.Tanh(), torch.nn.Linear(512, 512),
                                      torch.nn.Tanh(), torch.nn.Linear(512, zt.shape[1]))
            train_mlp(net, xt, zt, args.epochs)
            with torch.no_grad():
                zhat = net(xv)
            dim = X.shape[1]
        ag, hd, kl, r2 = teacher_on(zhat)
        print(f"{spec[:40]:40s} {dim:4d} {ag:7.2f} {hd:7.2f} {kl:8.4f} {r2:8.3f}   ({time.time() - t0:.0f} s)", flush=True)
        kept = np.where(keep)[0]
        for orc in args.oracle:
            m = np.zeros(len(kept), dtype=bool)
            for rg in orc.split(","):
                a, b = (int(v) for v in rg.split(":"))
                m |= (kept >= a) & (kept < b)
            zo = zhat.clone()
            zo[:, torch.as_tensor(m)] = zv[:, torch.as_tensor(m)]
            ag, hd, kl, r2 = teacher_on(zo)
            print(f"   + 원래 값 {orc:28s} {int(m.sum()):4d} {ag:7.2f} {hd:7.2f} {kl:8.4f} {r2:8.3f}", flush=True)


if __name__ == "__main__":
    main()
