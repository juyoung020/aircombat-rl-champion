"""진화 탐색 (v2 개발용, 일반형): python es2.py <spec.json> [gens] [games] [t_stop] [out.json]
spec = {"opps": [...], "fixed": {...}, "space": {이름: [시작, 표준편차, 아래, 위], ...}}
점수 = 상대별 (앞선 판 비율 - 뒤진 판 비율) 의 평균 + 0.3 x 평균 체력 차 (+-0.3 으로 자름) - 봇 실격 비율."""
import json
import sys
import time

import numpy as np

import fast2


def fitness(params, opps, games, seed0, t_stop):
    res = fast2.evaluate("dv", params, opps=opps, games=games, seed0=seed0, t_stop=t_stop)
    per = {}
    for o, rows in res.items():
        d = np.array([r["hb"] - r["ho"] for r in rows])
        lost = np.array([r["out"] == "loss" for r in rows])
        won = np.array([r["out"] == "win" for r in rows])
        ahead = np.mean(((d > 0.01) & ~lost) | won)
        behind = np.mean(((d < -0.01) & ~won) | lost)
        dq = np.mean([r["bmin"] <= 19001.0 for r in rows])
        per[o] = (ahead, behind, float(np.clip(d, -0.3, 0.3).mean()), dq, min(r["bmin"] for r in rows))
    import os
    if os.environ.get("TICK"):                              # 틱 차이로 채점 (체력 차 +-0.5 를 그대로)
        sc = []
        for o, rows in res.items():
            d = np.array([r["hb"] - r["ho"] for r in rows])
            sc.append(float(np.clip(d, -0.5, 0.5).mean()) * 2.0 + 0.5 * per[o][0] - 0.5 * per[o][1] - per[o][3])
        return float(np.mean(sc)), per
    return float(np.mean([a - b + 0.3 * m - 1.0 * q for a, b, m, q, _ in per.values()])), per


if __name__ == "__main__":
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    gens = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    games = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    t_stop = float(sys.argv[4]) if len(sys.argv) > 4 else 50.0
    out = sys.argv[5] if len(sys.argv) > 5 else None
    names = list(spec["space"])
    mean, SIG, LO, HI = (np.array([spec["space"][n][i] for n in names], dtype=float) for i in range(4))
    sig = SIG.copy()
    lam, mu = int(spec.get("lam", 10)), int(spec.get("mu", 3))
    rng = np.random.default_rng(int(spec.get("rng", 0)))
    P = lambda x: dict(spec["fixed"], **{n: float(v) for n, v in zip(names, x)})      # noqa: E731
    t0 = time.time()
    best_mean, best_score = mean.copy(), -9.0
    for gen in range(gens):
        seed0 = 61000 + (gen % 5) * 100
        pop = [np.clip(mean + sig * rng.standard_normal(len(mean)), LO, HI) for _ in range(lam)] + [mean.copy()]
        fit = [fitness(P(x), spec["opps"], games, seed0, t_stop) for x in pop]
        order = np.argsort([-f[0] for f in fit])
        elite = [pop[i] for i in order[:mu]]
        at_mean = fit[-1]
        if at_mean[0] > best_score:
            best_score, best_mean = at_mean[0], pop[-1].copy()
        detail = " ".join(f"{o.replace('exp_', '').replace('past_', '')[:6]}:{a:.0%}/{b:.0%}" for o, (a, b, m, q, lo) in at_mean[1].items())
        low = min(v[4] for v in at_mean[1].values())
        print(f"세대 {gen:2d} 시드 {seed0} | 최고 {fit[order[0]][0]:+.3f} · 평균점 {at_mean[0]:+.3f} [{detail}] 최저 {low:.0f} | "
              + " ".join(f"{n}={v:.4g}" for n, v in zip(names, mean)) + f"  [{time.time() - t0:.0f}s]", flush=True)
        mean = np.mean(elite, axis=0)
        sig = np.maximum(0.6 * sig + 0.4 * (np.std(elite, axis=0) + 0.15 * SIG), 0.1 * SIG)
        if out:
            json.dump(dict(spec=spec, names=names, mean=[float(v) for v in mean], best=[float(v) for v in best_mean], best_score=best_score, gen=gen),
                      open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print("끝 평균점:", json.dumps(dict(zip(names, (round(float(v), 3) for v in mean)))))
    print("가장 좋았던 평균점:", json.dumps(dict(zip(names, (round(float(v), 3) for v in best_mean)))), f"점수 {best_score:+.3f}")
