import sys, math
sys.path.insert(0, r"C:\aircombat-rl-private\student"); sys.path.insert(0, r"C:\aircombat-rl-private")
import multiprocessing as mp
def one(job):
    import torch, numpy as np
    import my_env_config, my_h2h
    from aircombat_gym.wvr import obs as O
    from gpu import autopilot as AP
    nmax = AP.NMaxTable("cpu", torch.float64)
    rows = []
    orig = my_env_config.Task.step
    def step(self, a):
        r = orig(self, a)
        a_, b_ = self._combat.ac["red"].state, self._combat.ac["blue"].state
        rows.append({"own_": (a_.track, a_.v, a_.h_ft, a_.x, a_.y, a_.h), "opp_": (b_.track, b_.v, b_.h_ft, b_.x, b_.y, b_.h)})
        return r
    my_env_config.Task.step = step
    seed, me, opp, red = job
    out = my_h2h._play((seed, me, opp, red, True))
    rows = [d for d in rows if d is not None]
    res = {}
    for who, pre in (("me" if red else "opp", "own_"), ("opp" if red else "me", "opp_")):
        hd = [d[pre][0] for d in rows]
        v = np.array([d[pre][1] for d in rows])
        h = np.array([d[pre][2] for d in rows])
        rng = np.array([math.dist(d["own_"][3:6], d["opp_"][3:6]) for d in rows])
        tr = np.abs((np.diff(hd) + math.pi) % (2 * math.pi) - math.pi) * 20 * 180 / math.pi
        nm = nmax(torch.tensor(v / 0.514444), torch.tensor(h)).numpy()
        om = 9.80665 * np.sqrt(np.clip(nm * nm - 1, 0, None)) / np.maximum(v, 1) * 180 / math.pi
        fight = rng[1:] < 3000
        tr, om = tr, om[1:]
        res[who] = dict(max_tr=float(tr.max()), p95=float(np.percentile(tr, 95)),
                        fight_mean=float(tr[fight].mean()) if fight.any() else float("nan"),
                        fight_cap=float(om[fight].mean()) if fight.any() else float("nan"),
                        fight_use90=float((tr[fight] >= 0.9 * om[fight]).mean()) if fight.any() else float("nan"),
                        cap_mean=float(om.mean()), spd=float(v.mean() / 0.514444))
    return opp.split("/")[-1].replace(".zip", "").split("\\")[-1], res
if __name__ == "__main__":
    me = sys.argv[1]
    import glob
    opps = sorted(glob.glob("C:/aircombat-ab/comp/results/round3.zips/*.zip"))
    jobs = [(94000 + s, me, o, red) for o in opps for s in range(3) for red in (True, False)]
    with mp.Pool(6) as p:
        res = p.map(one, jobs)
    import numpy as np
    from collections import defaultdict
    agg = defaultdict(lambda: defaultdict(list))
    for o, r in res:
        for who in ("me", "opp"):
            for k, v in r[who].items(): agg[(o, who)][k].append(v)
    print(f"{'상대':16s} {'누구':4s} {'최대선회':>7s} {'95%':>6s} {'교전평균':>7s} {'교전한계':>7s} {'한계90%이상':>9s} {'평균속도kt':>9s}")
    for o in sorted({k[0] for k in agg}):
        for who in ("me", "opp"):
            a = agg[(o, who)]
            print(f"{o:16s} {'우리' if who=='me' else '상대':4s} {np.nanmax(a['max_tr']):7.1f} {np.nanmean(a['p95']):6.1f} {np.nanmean(a['fight_mean']):7.1f} {np.nanmean(a['fight_cap']):7.1f} {100*np.nanmean(a['fight_use90']):8.0f}% {np.nanmean(a['spd']):9.0f}")
