"""그림자 다이브 매크로 실측: R(T) L(T) R(T) -> R 유지(H) -> 직진.  가속 유지.  시점 · T · H · 속도별."""
import sys, math, json, itertools
sys.path.insert(0, r"C:\aircombat-rl-private\student")
import my_env_config as E
from multiprocessing import Pool
def run(a):
    delay, T, Hs, spd, pre = a
    env = E.make_task(spawn=E.TRAIN_SPAWN, seed=1, selfplay=False, t_max=400)
    e = env
    while not hasattr(e, "verdict"): e = e.env
    env.reset(seed=1)
    c = [v for kk, v in vars(e).items() if hasattr(v, "health")][0]
    me = lambda: c.ac[e.seat].state
    n0 = int(delay*20); nT = int(T*20); nH = int(Hs*20)
    plan = [2]*nT + [0]*nT + [2]*nT + [2]*nH
    rec = []; maxbank = 0
    for i in range(n0 + len(plan) + 30*20):
        if i < n0: act = 3*1 + pre            # 준비: 직진 (pre: 속도 명령)
        elif i < n0 + len(plan): act = 3*plan[i-n0] + spd
        else: act = 4
        _, _, term, trunc, _ = env.step(act)
        s = me(); rec.append((i/20, s.h_ft - 20000, math.degrees(s.theta), s.v_kt))
        if i >= n0: maxbank = max(maxbank, abs(math.degrees(s.phi)))
        if term or trunc: break
    seg = rec[n0:]
    j = min(range(len(seg)), key=lambda q: seg[q][1])
    back = next((seg[q][0]-seg[0][0] for q in range(j, len(seg)) if seg[q][1] > -150), None)
    return dict(delay=delay, T=T, H=Hs, spd=spd, pre=pre, v0=round(seg[0][3]), min_dh=round(seg[j][1]),
                t_bottom=round(seg[j][0]-seg[0][0],1), back_s=back, max_up=round(max(x[1] for x in seg[j:])),
                maxbank=round(maxbank), dq=len(rec) < n0+len(plan)+600)
if __name__ == "__main__":
    jobs = list(itertools.product((0, 15, 30, 60, 100), (0.6, 0.8, 1.0, 1.2, 1.5), (2, 4, 6), (1, 2), (1, 2)))
    with Pool(6) as p:
        for r in p.imap_unordered(run, jobs): print(json.dumps(r), flush=True)
