"""v4 실험 1 실행: python probe_run.py [games] [모드,...]   (FAST2_EXTRA 로 상대 a..d)"""
import json
import math
import sys

import numpy as np

import fast2

C = {n: i for i, n in enumerate(fast2.COLS)}
OPPS = ["a", "b", "c", "d"]
HUNT = json.load(open("hunt1.out.json"))
BASE = {"module": "my_bt3", "tactic": "dive_p"}
BASE.update({n: float(v) for n, v in zip(HUNT["names"], HUNT["mean"]) if n not in ("p_kv", "p_v_lead")})


def analyse(g):
    tr = g["tr"]
    t = tr[:, C["t"]]
    tp = g["t_pass"]
    trig = next((x[1] for x in g["ev"] if x[0] == "trig"), None)
    over = None
    if tp is not None:
        w = (t > tp - 15.0) & (t < tp + 1.0) & (np.abs(np.degrees(tr[:, C["ophi"]])) > 100.0)
        if w.any():
            over = float(t[w][0])
        i = int(np.argmin(np.abs(t - tp)))
        dh = float(tr[i, C["oh"]] - tr[i, C["bh"]])
    else:
        dh = float("nan")
    lp = g["lead_pass"] if g["lead_pass"] is not None else 0.0
    return dict(tp=tp, trig=trig, over=over, dh=dh, lp=lp, fin=g["hb"] - g["ho"], out=g["out"])


if __name__ == "__main__":
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    modes = sys.argv[2].split(",") if len(sys.argv) > 2 else ["dive", "none", "fake", "weave", "slow"]
    print("모드 상대 | 상대 넘김 n/판 | 넘김-교차 중앙 | 넘김-봇방아쇠 중앙 | 교차때 상대-봇 고도 중앙 | 교차 뒤 앞섬/같음/뒤짐", flush=True)
    extra = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    for m in modes:
        res = fast2.evaluate("pr", dict(BASE, probe=m, **extra), opps=OPPS, games=games, seed0=81000, t_stop=float(extra.get("t_stop", 55.0)), trace=True)
        for o in OPPS:
            A = [analyse(g) for g in res[o]]
            n = len(A)
            ov = [a for a in A if a["over"] is not None and a["tp"] is not None]
            d1 = np.median([a["over"] - a["tp"] for a in ov]) if ov else float("nan")
            d2 = [a["over"] - a["trig"] for a in ov if a["trig"] is not None]
            dh = np.nanmedian([a["dh"] for a in A])
            lp = np.array([a["lp"] for a in A])
            print(f"{m:5s} {o} | {len(ov):2d}/{n} | {d1:+5.1f} | {np.median(d2) if d2 else float('nan'):+5.1f} | {dh:+6.0f} | "
                  f"{(lp > 0.01).sum()}/{(abs(lp) <= 0.01).sum()}/{(lp < -0.01).sum()} | 끝 앞섬/같음/뒤짐 "
                  f"{sum(a['fin'] > 0.01 for a in A)}/{sum(abs(a['fin']) <= 0.01 for a in A)}/{sum(a['fin'] < -0.01 for a in A)}", flush=True)
        json.dump({o: [analyse(g) for g in res[o]] for o in OPPS}, open(f"probe_{m}_{len(extra)}.json", "w"))
