"""v1 값으로 검증 상대 전부와: 어떻게 끝나나."""
import pickle
import sys
import time

import numpy as np

import fast2


def table(res):
    print("상대 | 승 패 무 | 첫 교차 시각, 교차 뒤 체력 차 평균 (앞섬/같음/뒤짐) | 사거리 시간 봇/상대 | 교차 수 | 최근접 m | 끝 체력 봇/상대 | 상대 최저 고도 | 일찍 진 판")
    for o, rows in res.items():
        w, l, d = fast2.wld(rows)
        lp = np.array([r["lead_pass"] if r["lead_pass"] is not None else 0.0 for r in rows])
        tp = [r["t_pass"] for r in rows if r["t_pass"] is not None]
        early = sum(r["out"] == "loss" and r["t"] < 119.9 for r in rows)
        tps = f"{np.mean(tp):5.1f}s" if tp else "  --  "
        print(f"{o:24s} | {w:4.0%} {l:4.0%} {d:4.0%} | {tps} {lp.mean():+.3f} ({(lp > 0.01).sum():2d}/{(abs(lp) <= 0.01).sum():2d}/{(lp < -0.01).sum():2d}) | "
              f"{np.mean([r['wb'] for r in rows]):.2f}/{np.mean([r['wo'] for r in rows]):.2f} | {np.mean([r['passes'] for r in rows]):.1f} | {np.mean([r['rmin'] for r in rows]):5.0f} | "
              f"{np.mean([r['hb'] for r in rows]):.2f}/{np.mean([r['ho'] for r in rows]):.2f} | {min(r['omin'] for r in rows):.0f} | {early}", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    res = fast2.evaluate("v2", {}, games=15, seed0=60000)
    pickle.dump(res, open("step1.pkl", "wb"))
    table(res)
    print(f"[{time.time() - t0:.0f}s]")
