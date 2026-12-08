"""진 판 해부: 모델 (빨강) 대 상대 zip, 판마다 스텝 정보 기록 -> 진 판의 마지막 몇 초 / 처음 맞기 시작한 때의 기하.
    python loss_why.py <모델 zip> <상대 zip> [판 수 40]"""
import sys, math
sys.path.insert(0, r"C:\aircombat-rl-private\student"); sys.path.insert(0, r"C:\aircombat-rl-private")
import multiprocessing as mp
def one(job):
    import my_env_config, my_h2h
    rows = []
    orig = my_env_config.Task.step
    def step(self, a):
        r = orig(self, a); i = r[4]
        rows.append({k: float(i[k]) for k in ("range", "ata", "aa", "own_health", "opp_health", "own_speed", "opp_speed", "alt_diff", "range_rate") if k in i})
        return r
    my_env_config.Task.step = step
    seed, me, opp, red = job
    out, t, _ = my_h2h._play((seed, me, opp, red, True))
    if not red:                                  # 빨강 = 상대 -> 내 쪽으로 뒤집는다
        rows = [dict(range=r["range"], ata=180 - abs(r["aa"]), aa=180 - abs(r["ata"]), own_health=r["opp_health"],
                     opp_health=r["own_health"], own_speed=r["opp_speed"], opp_speed=r["own_speed"],
                     alt_diff=-r["alt_diff"], range_rate=r["range_rate"]) for r in rows]
    return out, t, rows
def feat(rows, k0, k1):
    seg = rows[k0:k1]
    if not seg: return None
    n = len(seg)
    g = lambda k: sum(r[k] for r in seg) / n
    opp_ata = sum(180 - abs(r["aa"]) for r in seg) / n
    return dict(r=g("range"), my_ata=sum(abs(r["ata"]) for r in seg) / n, opp_ata=opp_ata, v=g("own_speed"), ov=g("opp_speed"), dalt=g("alt_diff"))
if __name__ == "__main__":
    me, opp = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    with mp.Pool(8) as p:
        res = p.map(one, [(97000 + s, me, opp, red) for s in range(n) for red in (True, False)])
    names = {"kill": "격추승", "died": "격추패", "mutual": "동시", "timeout": "시간초과", "draw": "무", "win": "판정승", "loss": "판정패"}
    from collections import Counter
    print("결과", Counter(names.get(o, o) for o, _, _ in res))
    for o, t, rows in res:
        if o == "kill": continue
        h = [r["own_health"] for r in rows]; oh = [r["opp_health"] for r in rows]
        first_hit = next((i for i in range(1, len(h)) if h[i] < h[i - 1]), None)
        my_first = next((i for i in range(1, len(oh)) if oh[i] < oh[i - 1]), None)
        fh = feat(rows, max(0, first_hit - 20), first_hit) if first_hit else None
        s = f"{names.get(o, o):4s} {t:5.0f}s 체력 나 {h[-1]:.2f} 상대 {oh[-1]:.2f} | 첫 맞음 {first_hit/20 if first_hit else -1:5.1f}s 첫 때림 {my_first/20 if my_first else -1:5.1f}s"
        if fh: s += f" | 맞기 직전 1s: 거리 {fh['r']:5.0f} 내ATA {fh['my_ata']:5.1f} 상대ATA {fh['opp_ata']:5.1f} 속도 {fh['v']:4.0f}/{fh['ov']:4.0f} 고도차 {fh['dalt']:+5.0f}"
        print(s)
