"""수직 실측 2: 무게가 늘어난 후반(지연 뒤) + 무작위 반전 주기 1~8 스텝."""
import sys, math, random, json, itertools
sys.path.insert(0, r"C:\aircombat-rl-private\student")
import my_env_config as E
from multiprocessing import Pool

def run(a):
    delay, k, spd, dur, seed = a
    return run2(delay, k, spd, dur, seed)

def run2(delay, k, spd, dur, seed):
    env = E.make_task(spawn=E.TRAIN_SPAWN, seed=seed, selfplay=False, t_max=400)
    e = env
    while not hasattr(e, "verdict"): e = e.env
    env.reset(seed=seed)
    c = [v for kk, v in vars(e).items() if hasattr(v, "health")][0]
    me = lambda: c.ac[e.seat].state
    rng = random.Random(seed)
    h0 = me().h_ft
    n0, n1, n2 = int(delay*20), int((delay+dur)*20), int((delay+dur+40)*20)
    hdg, left = 2, 0
    rec = []
    for i in range(n2):
        if n0 <= i < n1:
            ph = math.degrees(me().phi)
            # 되먹임 반전: 지금 명령 방향으로 뱅크가 k 도를 넘으면 반대로 (롤을 펌프질), k<0 이면 영점 통과 때
            if k > 0 and ((hdg == 2 and ph > k) or (hdg == 0 and ph < -k)):
                hdg = 2 - hdg
            elif k < 0 and ((hdg == 2 and ph > 0) or (hdg == 0 and ph < 0)) and abs(ph) > 5:
                hdg = 2 - hdg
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
    return dict(delay=delay, k=k, spd=spd, dur=dur, seed=seed, min_dh=round(seg[j][1]), t_min=seg[j][0],
                back_t=back, theta_up=round(max(x[2] for x in seg[j:]),1), v_min=round(seg[j][3]), ended=len(rec)<n2)

if __name__ == "__main__":
    jobs = list(itertools.product((0, 30), (40, 55, 65, 75, 85, -1), (0, 1, 2), (6, 15, 30), (1,)))
    with Pool(6) as p:
        for r in p.imap_unordered(run, jobs): print(json.dumps(r), flush=True)
