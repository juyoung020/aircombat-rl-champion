"""수직 실측 2: 무게가 늘어난 후반(지연 뒤) + 무작위 반전 주기 1~8 스텝."""
import sys, math, random, json, itertools
sys.path.insert(0, r"C:\aircombat-rl-private\student")
import my_env_config as E
from multiprocessing import Pool

def run(a):
    delay, mode, spd, dur, seed = a
    env = E.make_task(spawn=E.TRAIN_SPAWN, seed=seed, selfplay=False, t_max=400)
    e = env
    while not hasattr(e, "verdict"): e = e.env
    env.reset(seed=seed)
    c = [v for kk, v in vars(e).items() if hasattr(v, "health")][0]
    me = lambda: c.ac[e.seat].state
    rng = random.Random(seed)
    h0 = me().h_ft
    n0, n1, n2 = int(delay*20), int((delay+dur)*20), int((delay+dur+40)*20)
    hdg, left = 1, 0
    rec = []
    for i in range(n2):
        if n0 <= i < n1:
            if mode == "rand":
                if left <= 0: hdg = 2 - hdg if hdg != 1 else rng.choice((0, 2)); left = rng.randint(1, 8)
                left -= 1
            else:
                hdg = 2
            act = 3*hdg + spd
        else:
            act = 4
        _, _, term, trunc, info = env.step(act)
        s = me()
        rec.append((i/20, s.h_ft-h0, math.degrees(s.theta), s.v_kt))
        if term or trunc: break
    seg = rec[n0:]
    if not seg: return dict(a=a, ended_early=True)
    j = min(range(len(seg)), key=lambda q: seg[q][1])
    back = next((seg[q][0] for q in range(j, len(seg)) if seg[q][1] > -150), None)
    return dict(delay=delay, mode=mode, spd=spd, dur=dur, seed=seed, min_dh=round(seg[j][1]), t_min=seg[j][0],
                back_t=back, theta_up=round(max(x[2] for x in seg[j:]),1), v_min=round(seg[j][3]), ended=len(rec)<n2)

if __name__ == "__main__":
    jobs = list(itertools.product((0, 60, 100), ("rand", "sust"), (0, 1), (10, 30), (1, 2, 3)))
    with Pool(6) as p:
        for r in p.imap_unordered(run, jobs): print(json.dumps(r), flush=True)
