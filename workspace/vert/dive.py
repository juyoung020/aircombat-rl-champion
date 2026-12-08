"""수직 기습 실측: 좌우 흔들기로 고도를 일부러 떨어뜨리고 회복 -- 1,000 ft 안에서 되는가 (교수님 원본 JSBSim, CPU)."""
import sys, math, itertools, json
sys.path.insert(0, r"C:\aircombat-rl-private\student")
import my_env_config as E

def run(k, dur_s, spd, seed, hold_s=40.0):
    env = E.make_task(spawn=E.TRAIN_SPAWN, seed=seed, selfplay=False, t_max=120)
    e = env
    while not hasattr(e, "verdict"): e = e.env
    env.reset(seed=seed)
    c = [v for kk, v in vars(e).items() if hasattr(v, "health")][0]
    me = lambda: c.ac[e.seat].state
    h0 = me().h_ft; v0 = me().v_kt
    n_dive = int(dur_s * 20); n = n_dive + int(hold_s * 20)
    rec = []
    for i in range(n):
        if i < n_dive:
            hdg = 0 if (i // k) % 2 == 0 else 2          # -30 / +30 번갈아
            a = 3 * hdg + spd
        else:
            a = 4                                          # 유지
        _, _, term, trunc, info = env.step(a)
        s = me()
        rec.append((i / 20, s.h_ft - h0, math.degrees(s.theta), s.v_kt, math.degrees(s.phi)))
        if term or trunc: break
    dh = [r[1] for r in rec]
    imin = min(range(len(dh)), key=lambda j: dh[j])
    # 회복: 최저점 뒤 -150 ft 위로 돌아온 시각
    back = next((rec[j][0] for j in range(imin, len(rec)) if dh[j] > -150), None)
    th_rec = max(r[2] for r in rec[imin:]) if imin < len(rec) else 0
    return dict(k=k, dur=dur_s, spd=spd, seed=seed, min_dh=round(dh[imin]), t_min=rec[imin][0],
                max_dh=round(max(dh)), back_t=back, theta_up_max=round(th_rec, 1),
                v_at_min=round(rec[imin][3]), v0=round(v0), ended=len(rec) < n)

if __name__ == "__main__":
    out = []
    for k, dur, spd in itertools.product((1, 2, 4, 8, 10000), (5, 10, 20, 40), (0, 1, 2)):
        for seed in (1,):
            r = run(k, dur, spd, seed); out.append(r)
            print(json.dumps(r), flush=True)
