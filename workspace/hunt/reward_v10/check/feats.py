"""판별 특징 -- 보상과 무관하게 궤적에서 바로 잰 것 (이기는 공식 · 도주 판별 숫자, docs/리워드_설계_판10.md 3 절).

    python feats.py <out.npy> <자료> ...        자료 지정은 data.py 머리말

판마다 특징 (dict) 을 <out.npy> 에 적고 (report.py 가 읽는다), 표 넷을 찍는다: 첫 교차 틱 차 -> 결과, 진입 고도 차 -> 틱 차,
끝난 방식, 판정승의 교전 점수 E (이긴 쪽별).  `engage_score` 는 plugin_v10 의 E 와 같은 식의 넘파이판이다 (대조용).
"""
import collections
import math
import sys

import numpy as np
import torch

sys.path.insert(0, r"C:\aircombat-rl-private\student")
sys.path.insert(0, r"C:\aircombat-rl-private\student\gpu")
import combat as C  # noqa: E402

FT = 0.3048
TICK = 0.33 * 0.05


def geom(ep):
    g = C.look_batch(torch.as_tensor(ep["S"], dtype=torch.float64))
    return {k: v.numpy() for k, v in g.items()}


def engage_score(ep, g=None, who=0, tau=10.0, th0=60.0, r0=4000.0, r1=8000.0, pt_tau=15.0, pt_full=0.6, pt_deg=60.0):
    """판 끝에서 `who` 의 교전 점수 E (0 = 일직선 도주, 1 = 교전).  plugin_v10 과 같은 식."""
    g = g or geom(ep)
    S = ep["S"]
    hd = np.arctan2(S[:, who, 6], S[:, who, 7])
    d = np.abs((np.diff(hd) + np.pi) % (2 * np.pi) - np.pi)
    a, ap = math.exp(-0.05 / tau), math.exp(-0.05 / pt_tau)
    th = 0.0
    p = 0.0
    ata = g["ata"][:, who]
    for k in range(1, len(S)):
        th = th * a + (d[k - 1] if k >= 2 else 0.0)          # 플러그인은 판 첫 스텝의 방위 변화를 안 센다
        p = p * ap + (1 - ap) * (1.0 if ata[k] < math.radians(pt_deg) else 0.0)
    r = g["r"][-1, 0]
    e_turn = min(1.0, math.degrees(th) / th0)
    e_prox = float(np.clip((r1 - r) / (r1 - r0), 0, 1))
    e_pt = min(1.0, p / pt_full)
    return dict(E=max(e_turn * e_prox, e_pt), e_turn=e_turn, e_prox=e_prox, e_pt=e_pt, r_end=r,
                theta_deg=math.degrees(th))


def features(ep):
    g = geom(ep)
    S, hp, wez = ep["S"], ep["hp"], ep["wez"]
    T = len(S)
    r = g["r"][:, 0]
    f = dict(tag=ep["tag"], src=ep["src"], outcome=ep["outcome"], t_end=ep["t_end"], T=T,
             hp_me=hp[-1, 0], hp_op=hp[-1, 1], lead=hp[-1, 0] - hp[-1, 1])
    alive = (hp[-1, 0] > 0) and (hp[-1, 1] > 0)
    alt = S[:, :, 2] / FT
    inband = np.all(np.abs(alt[-1] - 20000.0) <= 1000.0)
    f["judged"] = bool(ep["outcome"] in ("kill", "died") and alive and inband and ep["t_end"] >= 119.0)
    f["dq"] = bool(ep["outcome"] in ("kill", "died", "mutual") and not inband)
    f["min_alt_me"], f["min_alt_op"] = alt[:, 0].min(), alt[:, 1].min()
    # 첫 교차: 1,500 m 안으로 처음 들어온 뒤 거리의 첫 극소
    inside = np.flatnonzero(r <= 1500.0)
    f["merge_t"] = f["tick1"] = f["dz_in"] = np.nan
    f["n_merge"] = 0
    if len(inside):
        k0 = inside[0]
        k1 = k0
        while k1 + 1 < T and r[k1 + 1] <= r[k1]:
            k1 += 1
        k2 = min(T - 1, k1 + 80)                     # 교차 뒤 4 초까지의 체력
        f["merge_t"] = k1 * 0.05
        f["dz_in"] = alt[k0, 1] - alt[k0, 0]          # + = 내가 아래
        f["tick1"] = ((1 - hp[k2, 1]) - (1 - hp[k2, 0])) / TICK
        f["dealt1"], f["taken1"] = 1 - hp[k2, 1], 1 - hp[k2, 0]
        f["r_min1"] = r[k1]
        # 사거리 구간 수 (1,500 m 안 구간이 5 초 넘게 떨어져 있으면 따로 센다)
        ins = (r <= 1500.0).astype(int)
        st = np.flatnonzero(np.diff(np.concatenate(([0], ins))) == 1)
        n, last = 0, -1e9
        for s in st:
            if s - last > 100:
                n += 1
            last = s
        f["n_merge"] = n
    f["wez_me"], f["wez_op"] = wez[:, 0].sum() * 0.05, wez[:, 1].sum() * 0.05
    f["wez_only_me"] = ((wez[:, 0] > 0.5) & (wez[:, 1] < 0.5)).sum() * 0.05
    f["wez_only_op"] = ((wez[:, 1] > 0.5) & (wez[:, 0] < 0.5)).sum() * 0.05
    for who, nm in ((0, "me"), (1, "op")):
        e = engage_score(ep, g, who)
        for k, v in e.items():
            f[f"{k}_{nm}"] = v
        hd = np.unwrap(np.arctan2(S[:, who, 6], S[:, who, 7]))
        k15 = max(0, T - 300)
        f[f"net15_{nm}"] = abs(math.degrees(hd[-1] - hd[k15]))
        f[f"ata_end_{nm}"] = math.degrees(g["ata"][-1, who])
    return f


def _main(argv):
    import data
    out, specs = argv[0], argv[1:]
    F = [features(e) for e in data.load_any(specs)]
    np.save(out, np.array(F, dtype=object))
    res = lambda f: {"kill": "W", "died": "L"}.get(f["outcome"], "D")          # noqa: E731
    print(f"판 (시점) {len(F)}  -> {out}")

    def bt(t):
        if t != t:
            return "5 교차 없음"
        return "0 <= -2 틱" if t <= -1.5 else "1 -1 틱" if t < -0.5 else "2 0 틱" if t < 0.5 else "3 +1 틱" if t < 1.5 else "4 >= +2 틱"

    def bz(d):
        return ("0 150 ft 넘게 위" if d < -150 else "1 50~150 ft 위" if d < -50 else "2 +-50 ft" if d <= 50
                else "3 50~150 ft 아래" if d <= 150 else "4 150 ft 넘게 아래")
    c = collections.defaultdict(collections.Counter)
    for f in F:
        c[bt(f["tick1"])][res(f)] += 1
    print("\n첫 교차 4 초 뒤 틱 차 (나 - 상대) -> 판 결과")
    for k in sorted(c):
        n = sum(c[k].values())
        print(f"  {k[2:]:10s} n={n:4d}  승 {c[k]['W'] / n:5.1%}  무 {c[k]['D'] / n:5.1%}  패 {c[k]['L'] / n:5.1%}")
    c = collections.defaultdict(list)
    for f in F:
        if f["tick1"] == f["tick1"]:
            c[bz(f["dz_in"])].append(f["tick1"])
    print("\n사거리 진입 때 고도 차 -> 첫 교차 틱 차")
    for k in sorted(c):
        v = np.array(c[k])
        print(f"  {k[2:]:16s} n={len(v):4d}  평균 {v.mean():+6.1f} 틱  2 틱 이상 앞섬 {np.mean(v >= 1.5):5.1%}  뒤짐 {np.mean(v <= -1.5):5.1%}")
    c = collections.Counter()
    for f in F:
        kind = ("판정" if f["judged"] else "실격" if f["dq"] else "격추" if f["outcome"] in ("kill", "died") else
                "동시 격추" if f["outcome"] == "mutual" else "동점 시간초과")
        c[(res(f), kind)] += 1
    print("\n끝난 방식 (시점):", {f"{a} {b}": n for (a, b), n in sorted(c.items())})
    J = [f for f in F if f["judged"] and f["outcome"] == "kill"]
    if J:
        E = np.array([f["E_me"] for f in J])
        lead = np.array([f["lead"] for f in J])
        print(f"\n판정승 {len(J)}: 체력 차 0.02 이하 {(lead <= 0.02).sum()},  E <= 0.25 {(E <= 0.25).sum()} · 0.25~0.5 {((E > 0.25) & (E <= 0.5)).sum()}"
              f" · 0.5~0.75 {((E > 0.5) & (E <= 0.75)).sum()} · > 0.75 {(E > 0.75).sum()}")
        by = collections.defaultdict(list)
        for f in J:
            a, _, b = f["tag"].rstrip("~").partition("|")
            by[b if f["tag"].endswith("~") else a].append(f)
        print(f"  {'이긴 쪽':28s} {'n':>3} {'E':>5} {'회전도':>6} {'끝 거리 km':>10} {'끝 ATA':>7} {'체력 차':>7}")
        for k in sorted(by):
            v = by[k]
            g = lambda n: np.mean([x[n] for x in v])                              # noqa: E731
            print(f"  {k:28s} {len(v):3d} {g('E_me'):5.2f} {g('theta_deg_me'):6.0f} {g('r_end_me') / 1000:10.1f} {g('ata_end_me'):7.0f} {g('lead'):7.3f}")


if __name__ == "__main__":
    _main(sys.argv[1:])
