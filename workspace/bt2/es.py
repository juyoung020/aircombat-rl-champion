"""진화 탐색 (v2 개발용): 전술 한 가지의 값을 상대 묶음에 맞춘다.
    python es.py <level|dive> <상대,상대,...> [gens] [games] [t_stop] ['<시작 json>'] [out.json]
점수 = 상대별 (앞선 판 비율 - 뒤진 판 비율) 의 평균 + 0.3 x 평균 체력 차 - 실격 벌점."""
import json
import sys
import time

import numpy as np

import fast2

SPACE = {
    "level": dict(names=["b8", "b5", "b35", "b25", "b18", "b12", "v_in", "gain"],
                  x0=[87.74, 55.72, 14.92, -4.09, -6.29, -1.04, 575.0, 4.2],
                  sig=[12.0, 10.0, 8.0, 5.0, 4.0, 3.0, 25.0, 0.8],
                  lo=[0.0, 0.0, -20.0, -20.0, -15.0, -10.0, 440.0, 1.0],
                  hi=[90.0, 80.0, 60.0, 40.0, 25.0, 15.0, 650.0, 8.0]),
    "dive": dict(names=["v_in", "r_dive", "b_dive", "b_far", "phi_ret", "gain", "k_trk", "floor_tgt", "m_span"],
                 x0=[474.0, 5800.0, 30.0, 60.0, 116.0, 4.2, 4.0, 19200.0, 250.0],
                 sig=[5.0, 500.0, 10.0, 12.0, 3.0, 0.8, 1.0, 60.0, 60.0],
                 lo=[466.0, 4600.0, 0.0, 20.0, 106.0, 1.5, 1.5, 19100.0, 100.0],
                 hi=[486.0, 7800.0, 70.0, 90.0, 124.0, 8.0, 8.0, 19500.0, 500.0]),
}


def to_params(kind, x):
    if kind == "level":
        return dict(b=[float(x[5]), float(x[4]), float(x[3]), float(x[2]), float(x[1]), float(x[0])], v_in=float(x[6]), gain=float(x[7]))
    d = dict(zip(SPACE["dive"]["names"], (float(v) for v in x)))
    d["dive"] = 1
    return d


def fitness(kind, x, opps, games, seed0, t_stop):
    res = fast2.evaluate("v2", to_params(kind, x), opps=opps, games=games, seed0=seed0, t_stop=t_stop)
    per = {}
    for o, rows in res.items():
        d = np.array([r["hb"] - r["ho"] for r in rows])
        lost = np.array([r["out"] == "loss" for r in rows])
        won = np.array([r["out"] == "win" for r in rows])
        ahead = np.mean(((d > 0.01) & ~lost) | won)
        behind = np.mean(((d < -0.01) & ~won) | lost)
        dq = np.mean([r["bmin"] < 19000.0 for r in rows])
        per[o] = (ahead, behind, float(np.clip(d, -0.3, 0.3).mean()), dq)
    score = np.mean([a - b + 0.3 * m - 1.0 * q for a, b, m, q in per.values()])
    return score, per


if __name__ == "__main__":
    kind = sys.argv[1]
    opps = sys.argv[2].split(",")
    gens = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    games = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    t_stop = float(sys.argv[5]) if len(sys.argv) > 5 else 55.0
    sp = SPACE[kind]
    mean = np.array(json.loads(sys.argv[6])) if len(sys.argv) > 6 and sys.argv[6] not in ("", "-") else np.array(sp["x0"], dtype=float)
    out = sys.argv[7] if len(sys.argv) > 7 else None
    SIG, LO, HI = (np.array(sp[k], dtype=float) for k in ("sig", "lo", "hi"))
    sig = SIG.copy()
    lam, mu = 10, 3
    rng = np.random.default_rng(0)
    t0 = time.time()
    best_mean, best_score = mean.copy(), -9.0
    for gen in range(gens):
        seed0 = 61000 + (gen % 5) * 100
        pop = [np.clip(mean + sig * rng.standard_normal(len(mean)), LO, HI) for _ in range(lam)] + [mean.copy()]
        fit = [fitness(kind, x, opps, games, seed0, t_stop) for x in pop]
        order = np.argsort([-f[0] for f in fit])
        elite = [pop[i] for i in order[:mu]]
        mean = np.mean(elite, axis=0)
        sig = np.maximum(0.6 * sig + 0.4 * (np.std(elite, axis=0) + 0.15 * SIG), 0.1 * SIG)
        at_mean = fit[-1]
        if at_mean[0] > best_score:
            best_score, best_mean = at_mean[0], pop[-1].copy()
        detail = " ".join(f"{o[:10]}:{a:.0%}/{b:.0%}" for o, (a, b, m, q) in at_mean[1].items())
        print(f"세대 {gen:2d} 시드 {seed0} | 최고 {fit[order[0]][0]:+.3f} · 직전 평균점 {at_mean[0]:+.3f} [{detail}] | "
              + " ".join(f"{n}={v:.1f}" for n, v in zip(sp["names"], mean)) + f"  [{time.time() - t0:.0f}s]", flush=True)
    print("끝 평균점:", json.dumps([round(float(v), 2) for v in mean]))
    print("가장 좋았던 평균점:", json.dumps([round(float(v), 2) for v in best_mean]), f"점수 {best_score:+.3f}")
    if out:
        json.dump(dict(kind=kind, opps=opps, mean=[float(v) for v in mean], best=[float(v) for v in best_mean], best_score=best_score), open(out, "w"))
