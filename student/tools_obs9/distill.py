"""정보 보존 검증 -- 66k 정책의 행동을 정답으로 작은 MLP 를 판 8 입력 / 판 9 입력으로 각각 학습해 비교한다 (CPU).

    python student/tools_obs9/collect.py --stride 3           # 먼저 특징을 모은다 (한 번)
    python student/tools_obs9/distill.py                      # 판 8 (420) 대 판 9 (정책 입력) 비교
    python student/tools_obs9/distill.py --exp v9 "v9+edge_own,edge_opp" "v9-기억" "v9+후보" pca94

입력 표기: `v8` (정책이 보는 420 칸), `v9` (`my_observation_v9.NAMES`), `none`, 뒤에 `+칸,칸` (더하기) ·
`-칸,칸` (빼기).  칸 자리에 묶음 이름 (`기억`, `전술` ...) 을 쓰면 그 묶음 전체, `후보` 는 `candidates.CANDIDATES` 전체다.
`+v8[182:202]` 는 판 8 의 그 칸 구간 (`docs/관측_판6.md` 의 번호) 을 그대로 더한다.
`pcaN` 은 판 8 의 420 칸을 주성분 N 개로 줄인 것 (학습 판에서 맞춘 선형 압축 -- 합성 칸과 견주는 기준).
`--frac 0.25` 는 학습 판의 그 비율만 쓴다 (적은 자료에서 얼마나 빨리 배우나).

학생 망은 MLP [256, 256] tanh, 손실은 정답 정책의 행동 확률에 대한 KL.  입력은 학습 판의 평균 · 표준편차로
정규화한다 (학습의 `ObsNorm` 과 같은 꼴, 자름 +-10).  **판 단위로 나눈다** -- 흐름마다 시드 쌍 (좌석 맞바꾼
두 판) 넷 중 하나가 hold-out 이다.  같은 판의 이웃 스텝이 학습 · 검증에 갈라 들어가면 일치율이 부풀기 때문이다.

출력: hold-out 행동 일치율 (9 행동 argmax), 기수 축 · 속도 축 일치율, KL(정답 || 학생), 학습 판 일치율.

`--target intent` 는 한 스텝의 행동 대신 **앞으로 0.5 초 · 2 초 동안의 평균 명령** (기수 · 속도, 정답 정책의 행동
확률로 낸 기대값의 구간 평균) 을 맞히게 한다.  정답 정책은 +-30 도 / 0 을 번갈아 눌러 선회율을 조절하므로
(같은 행동이 다음 스텝에도 이어지는 비율 52 %) 한 스텝 행동은 직전 행동에 크게 좌우된다 -- 구간 평균은 그
떨림을 걷어 낸 "어느 쪽으로 얼마나 도나 · 가속하나" 이고, 기하 · 기억 같은 전술 정보에 달려 있다.  출력은
hold-out R^2 넷 (기수 0.5 s · 2 s, 속도 0.5 s · 2 s).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
STUDENT = os.path.dirname(HERE)
ROOT = os.path.dirname(STUDENT)
DATA = os.environ.get("AIRCOMBAT_OBS9_DATA", "C:/aircombat-ab/obs9")
DEF_NPZ = os.path.join(DATA, "obs9_feats.npz")


def load(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["x8"], d["x9"] = d["x8"].astype(np.float32), d["x9"].astype(np.float32)
    d["names9"] = [str(n) for n in d["names9"]]
    return d


def split(d: dict) -> np.ndarray:
    """hold-out 마스크 (스텝 단위).  흐름마다 시드 쌍 (좌석 맞바꾼 두 판) 넷 중 하나."""
    ep, src = d["ep"], d["src"]
    test = np.zeros(len(ep), dtype=bool)
    for s in np.unique(src):
        eps = np.unique(ep[src == s])
        for j in range(len(eps) // 2 + len(eps) % 2):
            if j % 4 == int(s) % 4:
                for e in eps[2 * j:2 * j + 2]:
                    test |= ep == e
    return test


def columns(spec: str, d: dict, V9) -> tuple[np.ndarray, list[str]]:
    """입력 표기 -> (특징 행렬, 칸 이름)."""
    groups = dict(V9.GROUPS)
    groups["후보"] = tuple(n for n in d["names9"] if n not in V9.NAMES)
    n9 = d["names9"]
    i9 = {n: i for i, n in enumerate(n9)}

    def expand(tok: str) -> list[str]:
        out = []
        for t in tok.split(","):
            t = t.strip()
            if t:
                out += list(groups[t]) if t in groups else [t]
        return out

    base, rest = spec, ""
    for i, ch in enumerate(spec):
        if ch in "+-" and i > 0:
            base, rest = spec[:i], spec[i:]
            break
    parts, cur = [], ""
    for ch in rest:
        if ch in "+-" and cur:
            parts.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        parts.append(cur)
    use = list(V9.NAMES) if base == "v9" else []
    for p in parts:
        names = expand(p[1:])
        if p[0] == "+":
            use += [n for n in names if n not in use]
        else:
            use = [n for n in use if n not in names]
    extra8 = []                                                      # 판 8 의 칸 구간을 그대로 더한다
    for t in [n for n in use if n.startswith("v8[")]:
        a, b = (int(v) for v in t[3:-1].split(":"))
        use.remove(t)
        extra8 += list(range(a, b))
    cols, names = [], []
    if extra8:
        cols.append(d["x8"][:, extra8])
        names += [f"v8_{j}" for j in extra8]
    if base.startswith("pca"):
        k = int(base[3:])
        x = d["x8"][:, d["keep"].astype(bool)].astype(np.float64)
        tr = ~split(d)
        mu, sd = x[tr].mean(0), x[tr].std(0)
        z = (x - mu) / np.where(sd < 1e-6, 1.0, sd)
        w, v = np.linalg.eigh(np.cov(z[tr].T))
        cols.append((z @ v[:, ::-1][:, :k]).astype(np.float32))
        names += [f"pc{i}" for i in range(k)]
    if base == "v8":
        keep = d["keep"].astype(bool)
        cols.append(d["x8"][:, keep])
        names += [f"v8_{j}" for j in np.where(keep)[0]]
    if use:
        cols.append(d["x9"][:, [i9[n] for n in use]])
        names += use
    return np.concatenate(cols, 1), names


def fit(X: np.ndarray, logit: np.ndarray, test: np.ndarray, seed: int, hidden=(256, 256), epochs: int = 40,
        batch: int = 2048, lr: float = 1e-3, verbose: bool = False, train: np.ndarray | None = None) -> dict:
    """학생 하나를 학습해 hold-out 점수를 낸다.  `train` 은 학습에 쓸 스텝 마스크 (기본 = hold-out 아닌 전부)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr = ~test if train is None else train
    xt, xv = X[tr], X[test]
    mu, sd = xt.mean(0), xt.std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    norm = lambda a: torch.as_tensor(np.clip((a - mu) / sd, -10.0, 10.0), dtype=torch.float32)   # noqa: E731
    xt, xv = norm(xt), norm(xv)
    lt, lv = torch.as_tensor(logit[tr]), torch.as_tensor(logit[test])
    pt, pv = torch.softmax(lt, -1), torch.softmax(lv, -1)
    lpt, lpv = torch.log_softmax(lt, -1), torch.log_softmax(lv, -1)
    layers, w = [], X.shape[1]
    for h in hidden:
        layers += [torch.nn.Linear(w, h), torch.nn.Tanh()]
        w = h
    net = torch.nn.Sequential(*layers, torch.nn.Linear(w, 9))
    n = len(xt)
    batch = min(batch, max(64, n // 16))
    steps = epochs * (n // batch)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr * 3, total_steps=steps, pct_start=0.1)

    def kl(x, p, lp):
        return (p * (lp - torch.log_softmax(net(x), -1))).sum(-1).mean()

    def score(x, p, lp, l):
        with torch.no_grad():
            out = net(x)
            a, b = out.argmax(-1), l.argmax(-1)
            return dict(agree=(a == b).float().mean().item() * 100,
                        hdg=((a // 3) == (b // 3)).float().mean().item() * 100,
                        spd=((a % 3) == (b % 3)).float().mean().item() * 100,
                        kl=(p * (lp - torch.log_softmax(out, -1))).sum(-1).mean().item())

    for ep in range(epochs):
        perm = torch.as_tensor(rng.permutation(n))
        for i in range(n // batch):
            j = perm[i * batch:(i + 1) * batch]
            loss = kl(xt[j], pt[j], lpt[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        if verbose and (ep + 1) % 10 == 0:
            print(f"    에폭 {ep + 1}: 학습 KL {loss.item():.4f}  hold-out {score(xv, pv, lpv, lv)}", flush=True)
    te, tr = score(xv, pv, lpv, lv), score(xt, pt, lpt, lt)
    return dict(te, train_agree=tr["agree"], train_kl=tr["kl"])


INTENT_STEPS = (10, 40)            # 0.5 s, 2 s


def intent_targets(d: dict) -> np.ndarray:
    """(N, 4) -- 앞으로 K 스텝 (같은 판 안) 의 평균 기대 명령: [기수 0.5 s, 기수 2 s, 속도 0.5 s, 속도 2 s]."""
    lg = d["logit"].astype(np.float64)
    p = np.exp(lg - lg.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    a = np.arange(9)
    e = np.stack([p @ (a // 3 - 1.0), p @ (a % 3 - 1.0)], 1)          # 스텝별 기대 명령 (기수, 속도)
    ep = d["ep"]
    out = np.zeros((len(e), 4))
    for s0 in np.r_[0, np.where(np.diff(ep) != 0)[0] + 1]:
        s1 = s0 + int((ep[s0:] == ep[s0]).sum()) if s0 < len(ep) else s0
        seg = e[s0:s1]
        c = np.vstack([np.zeros((1, 2)), np.cumsum(seg, 0)])
        n = len(seg)
        for j, k in enumerate(INTENT_STEPS):
            k = max(1, k // int(d.get("stride", 1)))
            hi = np.minimum(np.arange(n) + k, n)
            m = (c[hi] - c[np.arange(n)]) / (hi - np.arange(n))[:, None]
            out[s0:s1, j], out[s0:s1, 2 + j] = m[:, 0], m[:, 1]
    return out.astype(np.float32)


def fit_intent(X: np.ndarray, Y: np.ndarray, test: np.ndarray, seed: int, hidden=(256, 256), epochs: int = 40,
               batch: int = 2048, lr: float = 1e-3, train: np.ndarray | None = None) -> np.ndarray:
    """앞으로의 평균 명령 회귀.  hold-out R^2 넷."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr = ~test if train is None else train
    mu, sd = X[tr].mean(0), X[tr].std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    norm = lambda a: torch.as_tensor(np.clip((a - mu) / sd, -10.0, 10.0), dtype=torch.float32)   # noqa: E731
    xt, xv = norm(X[tr]), norm(X[test])
    ym, ys = Y[tr].mean(0), Y[tr].std(0)
    yt, yv = torch.as_tensor((Y[tr] - ym) / ys), torch.as_tensor((Y[test] - ym) / ys)
    layers, w = [], X.shape[1]
    for h in hidden:
        layers += [torch.nn.Linear(w, h), torch.nn.Tanh()]
        w = h
    net = torch.nn.Sequential(*layers, torch.nn.Linear(w, Y.shape[1]))
    n = len(xt)
    batch = min(batch, max(64, n // 16))
    steps = epochs * (n // batch)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr * 3, total_steps=steps, pct_start=0.1)
    for _ in range(epochs):
        perm = torch.as_tensor(rng.permutation(n))
        for i in range(n // batch):
            j = perm[i * batch:(i + 1) * batch]
            loss = ((net(xt[j]) - yt[j]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    with torch.no_grad():
        err = ((net(xv) - yv) ** 2).mean(0)
    return (1.0 - err / yv.var(0)).numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=DEF_NPZ)
    ap.add_argument("--target", choices=("action", "intent"), default="action")
    ap.add_argument("--exp", nargs="+", default=["v8", "v9"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--hidden", default="256,256")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--frac", type=float, default=1.0, help="학습 판 중 쓸 비율 (판 단위)")
    args = ap.parse_args()
    torch.set_num_threads(min(4, args.threads))
    sys.path.insert(0, ROOT)
    sys.path.insert(0, STUDENT)
    import my_observation_v9 as V9

    d = load(args.npz)
    test = split(d)
    lg = d["logit"]
    a = lg.argmax(-1)
    maj = np.bincount(a[~test], minlength=9).argmax()
    print(f"스텝 {len(a)} (학습 {int((~test).sum())}, hold-out {int(test.sum())}), 판 {len(np.unique(d['ep']))} "
          f"(hold-out {len(np.unique(d['ep'][test]))})")
    print(f"기준선: 가장 흔한 행동만 내면 hold-out 일치 {(a[test] == maj).mean() * 100:.1f} %")
    hidden = tuple(int(h) for h in args.hidden.split(","))
    train = None
    if args.frac < 1.0:
        eps = np.unique(d["ep"][~test])
        pick = np.random.default_rng(123).permutation(eps)[:max(1, int(round(len(eps) * args.frac)))]
        train = np.isin(d["ep"], pick)
        print(f"학습 판 {len(pick)} / {len(eps)} 개만 쓴다 ({int(train.sum())} 스텝)")
    print(f"학생 MLP {list(hidden)} tanh, {args.epochs} 에폭, 시드 {args.seeds} 개 평균 (+- 표준편차)\n")
    if args.target == "intent":
        Y = intent_targets(d)
        print(f"{'입력':38s} {'칸':>4s} {'기수 0.5s':>14s} {'기수 2s':>14s} {'속도 0.5s':>14s} {'속도 2s':>14s}   (hold-out R^2)")
        for spec in args.exp:
            X, names = columns(spec, d, V9)
            t0 = time.time()
            rs = np.array([fit_intent(X, Y, test, s, hidden, args.epochs, train=train) for s in range(args.seeds)])
            m, sd = rs.mean(0), rs.std(0)
            print(f"{spec[:38]:38s} {X.shape[1]:4d} " + " ".join(f"{m[i]:7.4f}+-{sd[i]:.4f}" for i in (0, 1, 2, 3))
                  + f"   ({time.time() - t0:.0f} s)", flush=True)
        return
    print(f"{'입력':38s} {'칸':>4s} {'일치 %':>12s} {'기수 %':>7s} {'속도 %':>7s} {'KL':>15s} {'학습 일치 %':>10s} {'학습 KL':>8s}")
    for spec in args.exp:
        X, names = columns(spec, d, V9)
        t0 = time.time()
        rs = [fit(X, lg, test, s, hidden, args.epochs, verbose=args.verbose, train=train) for s in range(args.seeds)]
        m = {k: (np.mean([r[k] for r in rs]), np.std([r[k] for r in rs])) for k in rs[0]}
        print(f"{spec[:38]:38s} {X.shape[1]:4d} {m['agree'][0]:6.2f}+-{m['agree'][1]:4.2f} {m['hdg'][0]:7.2f} "
              f"{m['spd'][0]:7.2f} {m['kl'][0]:8.4f}+-{m['kl'][1]:.4f} {m['train_agree'][0]:10.2f} "
              f"{m['train_kl'][0]:8.4f}   ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
