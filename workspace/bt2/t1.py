"""설정 하나를 상대 몇에 (첫 교차까지 또는 끝까지): python t1.py '<params json>' 상대,상대 [games] [t_stop] [seed0]"""
import json
import sys
import time

import numpy as np

import os
import fast2
BOT = os.environ.get("BOT", "dv")

if __name__ == "__main__":
    params = json.loads(sys.argv[1])
    opps = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] != "all" else fast2.NAMES
    games = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    t_stop = float(sys.argv[4]) if len(sys.argv) > 4 else 999.0
    seed0 = int(sys.argv[5]) if len(sys.argv) > 5 else 60000
    t0 = time.time()
    res = fast2.evaluate(BOT, params, opps=opps, games=games, seed0=seed0, t_stop=t_stop)
    print(json.dumps(params, ensure_ascii=False))
    print("상대 | 승 패 무 | 교차 시각  교차 뒤 체력 차 (앞섬/같음/뒤짐) | 사거리 시간 봇/상대 | 최근접 | 봇 최저 고도 (최솟값) 상대 최저 | 봇 실격")
    tw = tl = 0
    for o, rows in res.items():
        w, l, d = fast2.wld(rows)
        tw += w; tl += l
        lp = np.array([(r["lead_pass"] if r["lead_pass"] is not None else r["hb"] - r["ho"]) for r in rows])
        tp = [r["t_pass"] for r in rows if r["t_pass"] is not None]
        dq = sum(r["bmin"] < 19000.0 for r in rows)
        print(f"{o:24s} | {w:4.0%} {l:4.0%} {d:4.0%} | {np.mean(tp) if tp else 0:5.1f}s {lp.mean():+.3f} ({(lp > 0.01).sum():2d}/{(abs(lp) <= 0.01).sum():2d}/{(lp < -0.01).sum():2d}) | "
              f"{np.mean([r['wb'] for r in rows]):.2f}/{np.mean([r['wo'] for r in rows]):.2f} | {np.mean([r['rmin'] for r in rows]):5.0f} | "
              f"{np.mean([r['bmin'] for r in rows]):6.0f} ({min(r['bmin'] for r in rows):6.0f}) {np.mean([r['omin'] for r in rows]):6.0f} | {dq}", flush=True)
    n = len(res)
    print(f"평균 승 {tw / n:.1%} 패 {tl / n:.1%}   [{time.time() - t0:.0f}s]")
