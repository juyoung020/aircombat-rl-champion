"""끝까지 돌려 판의 끝난 꼴을 센다: python cat1.py '<params json>' <상대|all> [games] [seed0]"""
import json
import sys

import numpy as np

import fast2
import sw

if __name__ == "__main__":
    params = json.loads(sys.argv[1])
    opps = sw.GROUPS.get(sys.argv[2]) or sys.argv[2].split(",")
    games = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    seed0 = int(sys.argv[4]) if len(sys.argv) > 4 else 70000
    res = fast2.evaluate(__import__("os").environ.get("BOT", "dv"), params, opps=opps, games=games, seed0=seed0)
    print(json.dumps(params, ensure_ascii=False))
    print("상대 | 승 패 무 | 승: 격추·상대실격·시간 | 패: 격추·봇실격·시간 | 무: 무교전·맞고도 같음 | 첫 교차 뒤 앞섬/같음/뒤짐 | 교차 시각 | 봇 최저")
    tot = np.zeros(3)
    for o in opps:
        rows = res[o]
        n = len(rows)
        d = np.array([r["hb"] - r["ho"] for r in rows])
        won = np.array([r["out"] == "win" or (r["out"] in (None, "draw") and x > 0.01) for r, x in zip(rows, d)])
        lost = np.array([r["out"] == "loss" or (r["out"] in (None, "draw") and x < -0.01) for r, x in zip(rows, d)])
        kill = sum(r["out"] == "win" and r["ho"] <= 0.02 for r in rows)
        odq = sum(r["out"] == "win" and r["ho"] > 0.02 for r in rows)
        died = sum(r["out"] == "loss" and r["hb"] <= 0.02 for r in rows)
        bdq = sum(r["out"] == "loss" and r["hb"] > 0.02 for r in rows)
        noeng = sum((not w) and (not l) and r["hb"] > 0.999 and r["ho"] > 0.999 for r, w, l in zip(rows, won, lost))
        lp = np.array([(r["lead_pass"] if r["lead_pass"] is not None else 0.0) for r in rows])
        tp = [r["t_pass"] for r in rows if r["t_pass"] is not None]
        tot += [won.mean(), lost.mean(), 1 - won.mean() - lost.mean()]
        print(f"{o:24s} | {won.mean():4.0%} {lost.mean():4.0%} {1 - won.mean() - lost.mean():4.0%} | {kill:2d} {odq:2d} {int(won.sum()) - kill - odq:2d} | {died:2d} {bdq:2d} {int(lost.sum()) - died - bdq:2d} | "
              f"{noeng:2d} {n - int(won.sum()) - int(lost.sum()) - noeng:2d} | {(lp > 0.01).sum():2d}/{(abs(lp) <= 0.01).sum():2d}/{(lp < -0.01).sum():2d} | {np.mean(tp) if tp else 0:5.1f} | {min(r['bmin'] for r in rows):.0f}", flush=True)
    print("평균 승 {:.1%} 패 {:.1%} 무 {:.1%}".format(*(tot / len(opps))))
