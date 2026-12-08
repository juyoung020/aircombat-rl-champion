"""출발 유형별로 망이 출발 칸을 얼마나 쓰나 (12-02 사용자 "스폰 유형별로 그 스폰에서 얼마나 관측을 이용하나, 케이스마다").

    python tools_v11/spawn_by_case.py <잣대 npz> <스냅샷 zip>... [--json out.json]

잣대 = `spawn_ref.py record` 가 교수님 match.py 로 모은 실제 입력 (관측 첫 칸 기준 진짜 출발이 정해져 있다).
진짜 출발마다:
    지우기      출발 7 칸을 0 으로 -- 기수 argmax 가 바뀌는 스텝 비율, 기수 차 평균 [도], 속도 (확률 평균) 차 평균 [kt], KL
    바꿔 끼우기  다른 출발 하나로 -- 출발 x 출발 표 (기수가 바뀌는 비율)
    시간대      판 시작부터 0-5 · 5-20 · 20-60 · 60 초- 의 지우기 비율 (t_remaining 칸, 정책은 안 보지만 잣대에는 있다)
    기여 몫     고른 기수의 Integrated Gradients 중 출발 7 칸 몫, 출발 묶음이 115 칸 중 몇 위인가 (가린 칸 빼고)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import interp_net as IN  # noqa: E402

T_IDX, T_MAX = 51, 120.0
TBINS = ((0, 5), (5, 20), (20, 60), (60, 1e9))
N5 = 5                                                  # 대회 다섯 (그 외 제외)


@torch.no_grad()
def _out(net, x):
    lg = net(x)
    lp = torch.log_softmax(lg[:, :net.nh], -1)
    sp = (torch.softmax(lg[:, net.nh:], -1) * net.sp_grid).sum(-1)
    return lp, lp.argmax(1), sp


def by_case(net, X: np.ndarray, ig_rows: int = 1200, ig_steps: int = 24, seed: int = 0) -> dict:
    x = torch.tensor(np.asarray(X, dtype=np.float32))[:, :net.n_obs]
    cls = x[:, IN.SP0:IN.SP0 + IN.SP_N].argmax(1)
    side = x[:, IN.SP0 + IN.SP_N].clone()
    el = (1.0 - x[:, T_IDX]) * T_MAX
    lp0, hd0, sp0 = _out(net, x)

    def cmp(xc):
        lp, hd, sp = _out(net, xc)
        return (hd != hd0), (net.hd_grid[hd] - net.hd_grid[hd0]).abs(), (sp - sp0).abs(), (lp0.exp() * (lp0 - lp)).sum(-1)

    zf, zdh, zdv, zkl = cmp(IN._with_spawn(x, None, side))
    sw = [cmp(IN._with_spawn(x, c, side)) for c in range(N5)]
    keep = net.keep.clone().bool()
    names = list(__import__("my_observation_v13").NAMES)
    groups = {n: [i] for i, n in enumerate(names) if i < IN.SP0 and bool(keep[i])}
    groups["출발 7 칸"] = list(range(IN.SP0, IN.SP0 + IN.SP_N + 1))
    from captum.attr import IntegratedGradients
    igf = IntegratedGradients(lambda t: net(t)[:, :net.nh])
    g = torch.Generator().manual_seed(seed)
    res = {}
    for c in range(N5):
        m = cls == c
        n = int(m.sum())
        if not n:
            continue
        r = dict(n=n, zero=float(zf[m].float().mean()), zero_dh=float(zdh[m].mean()), zero_dv=float(zdv[m].mean()),
                 zero_kl=float(zkl[m].mean()),
                 zero_dh_changed=float(zdh[m & zf].mean()) if int((m & zf).sum()) else 0.0)
        r["swap"] = {IN.SPAWN_KO[c2]: (None if c2 == c else round(float(sw[c2][0][m].float().mean()), 4)) for c2 in range(N5)}
        r["swap_dh"] = {IN.SPAWN_KO[c2]: (None if c2 == c else round(float(sw[c2][1][m].mean()), 3)) for c2 in range(N5)}
        r["time"] = {}
        for a, b in TBINS:
            mt = m & (el >= a) & (el < b)
            r["time"][f"{a}-{'' if b > 1e8 else int(b)}"] = (round(float(zf[mt].float().mean()), 4), int(mt.sum()))
        idx = m.nonzero().flatten()
        idx = idx[torch.randperm(len(idx), generator=g)[:ig_rows]]
        xs = x[idx]
        with torch.enable_grad():
            ig = igf.attribute(xs, baselines=net.shift.unsqueeze(0).expand(len(idx), -1), target=hd0[idx], n_steps=ig_steps,
                               internal_batch_size=4096).detach().abs()
        ig = ig * keep[None, :].float()
        tot = float(ig.sum().clamp(min=1e-12))
        share = {k: float(ig[:, v].sum()) / tot for k, v in groups.items()}
        rank = sorted(share, key=share.get, reverse=True)
        r["ig"] = share["출발 7 칸"]
        r["ig_rank"] = rank.index("출발 7 칸") + 1
        r["ig_n"] = len(rank)
        r["ig_top"] = [(k, round(share[k], 4)) for k in rank[:5]]
        res[IN.SPAWN_KO[c]] = r
    return res


def show(name: str, res: dict) -> None:
    print(f"\n=== {name}")
    print(f"{'출발':6s} {'줄':>6s} {'지우기':>7s} {'(기수차 바뀐것)':>14s} {'속도차':>7s} {'KL':>7s} {'기여':>6s} {'순위':>8s}   시간대 지우기 (0-5 · 5-20 · 20-60 · 60- 초)")
    for k, r in res.items():
        tb = " · ".join(f"{v[0]:.1%}" for v in r["time"].values())
        print(f"{k:6s} {r['n']:6,d} {r['zero']:7.1%} {r['zero_dh_changed']:11.1f} 도 {r['zero_dv']:5.2f}kt {r['zero_kl']:7.4f} {r['ig']:6.2%} {r['ig_rank']:3d}/{r['ig_n']:3d}   {tb}")
    print("바꿔 끼우기 (행 = 진짜 출발, 열 = 끼운 출발, 기수가 바뀌는 비율)")
    ks = list(res)
    print("        " + "".join(f"{k:>9s}" for k in IN.SPAWN_KO[:N5]))
    for k in ks:
        print(f"  {k:6s}" + "".join(f"{'-':>9s}" if v is None else f"{v:9.1%}" for v in res[k]["swap"].values()))
    print("출발마다 기여 위 5 칸: ")
    for k, r in res.items():
        print(f"  {k:6s} " + " · ".join(f"{n} {v:.1%}" for n, v in r["ig_top"]))


def main(a: list) -> int:
    out = None
    if "--json" in a:
        i = a.index("--json"); out = a[i + 1]; a = a[:i] + a[i + 2:]
    torch.set_num_threads(8)
    with np.load(a[0]) as d:
        X = d["X"]
    allr = {}
    for z in a[1:]:
        net = IN.load_policy(z)
        r = by_case(net, X)
        show(Path(z).stem, r)
        allr[Path(z).stem] = r
    if out:
        Path(out).write_text(json.dumps(allr, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
