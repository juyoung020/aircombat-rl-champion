import sys, math
sys.path.insert(0, r"C:\aircombat-rl-private\student"); sys.path.insert(0, r"C:\aircombat-rl-private")
import multiprocessing as mp
ROWS = []
HOOKED = False
def one(job):
    global HOOKED
    import my_env_config, my_h2h
    if not HOOKED:
        orig = my_env_config.Task.step
        def step(self, a):
            r = orig(self, a); i = r[4]
            A, B = self._combat.ac["red"].state, self._combat.ac["blue"].state
            ROWS.append((float(i["range"]), float(i["ata"]), float(i["aa"]), float(i["own_health"]), float(i["opp_health"]),
                         float(i["own_speed"]), float(i["opp_speed"]), A.h_ft, B.h_ft))
            return r
        my_env_config.Task.step = step
        HOOKED = True
    ROWS.clear()
    seed, me, opp, red = job
    out, t, _ = my_h2h._play((seed, me, opp, red, True))
    rows = list(ROWS)
    if not red:
        rows = [(R, 180 - abs(aa), 180 - abs(ata), oh, h, ov, v, hb, ha) for R, ata, aa, h, oh, v, ov, ha, hb in rows]
    return job, out, t, rows
if __name__ == "__main__":
    tag = sys.argv[1]; me = sys.argv[2]; opps = sys.argv[3].split(","); n = int(sys.argv[4])
    jobs = [(97000 + s, me, o, red) for o in opps for s in range(n) for red in (True, False)]
    with mp.Pool(4) as p:
        res = p.map(one, jobs)
    import numpy as np
    for (seed, _, o, red), out, t, rows in res:
        a = np.array(rows); R, ata, aa, h, oh, v, ov, al, oal = a.T
        oata = 180 - np.abs(aa); ata = np.abs(ata)
        k3 = np.where(R < 3000)[0]
        k7 = np.where(R < 700)[0]
        def m(x, a0, a1):
            s = x[int(a0 * 20):int(a1 * 20)]; return s.mean() if len(s) else float('nan')
        fh = next((i for i in range(1, len(h)) if h[i] < h[i - 1]), None); mh = next((i for i in range(1, len(oh)) if oh[i] < oh[i - 1]), None)
        dz7 = (oal[k7[0]] - al[k7[0]]) if len(k7) else float('nan')
        f3 = R < 3000
        print(f"{tag} {o.split('/')[-1][:14]:14s} s{seed % 1000:02d} {'R' if red else 'B'} {out:8s} t{len(R) / 20:4.0f} hp {h[-1]:.2f}/{oh[-1]:.2f} "
              f"minR {R.min():5.0f}@{R.argmin() / 20:4.0f}s <3km {f3.sum() / 20:4.0f}s first3 {k3[0] / 20 if len(k3) else -1:4.0f} "
              f"v 0-30 {m(v, 0, 30):4.0f}/{m(ov, 0, 30):4.0f} 30-60 {m(v, 30, 60):4.0f}/{m(ov, 30, 60):4.0f} 60-120 {m(v, 60, 120):4.0f}/{m(ov, 60, 120):4.0f} "
              f"hit me {fh / 20 if fh else -1:5.1f} him {mh / 20 if mh else -1:5.1f} "
              f"minalt {al.min():6.0f}/{oal.min():6.0f} dz700(opp-me) {dz7:+5.0f} lower150@3km {(((oal - al) > 150) & f3).sum() / 20:4.0f}s "
              f"meanATA@3km {ata[f3].mean() if f3.any() else float('nan'):4.0f}/{oata[f3].mean() if f3.any() else float('nan'):4.0f}")
