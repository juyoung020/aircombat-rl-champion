"""설정 여러 개 x 상대 여러 개: python sw.py <상대,상대|all> <games> <t_stop> <seed0> '<json>' '<json>' ...
칸 = 앞섬%/뒤짐% (끝까지 돌리면 승/패), 괄호 = 봇 최저 고도의 최솟값."""
import json
import os
import sys
import time

import numpy as np

import fast2

BOT = os.environ.get("BOT", "dv")
FAM = "past_x512_it66010,past_x512_it50100,exp_반격거북이_it38409,exp_늦게덤빔_it71700,exp_선회전_it71700,exp_압박돌격_it71700,exp_정면저격_it71700".split(",")
EXP = FAM[3:]
DIV = [n for n in fast2.NAMES if n not in FAM]
GROUPS = dict(all=fast2.NAMES, fam=FAM, exp=EXP, div=DIV)


def cell(rows):
    d = np.array([r["hb"] - r["ho"] for r in rows])
    lost = np.array([r["out"] == "loss" for r in rows])
    won = np.array([r["out"] == "win" for r in rows])
    ahead = np.mean(((d > 0.01) & ~lost) | won)
    behind = np.mean(((d < -0.01) & ~won) | lost)
    return ahead, behind, min(r["bmin"] for r in rows), float(np.mean(d)), np.mean([r["omin"] <= 19001 for r in rows]), np.mean([r["bmin"] <= 19001 for r in rows]), np.mean([r["omin"] for r in rows]), float(np.mean([r["t_pass"] for r in rows if r["t_pass"]] or [0])), float(np.mean([r["omin"] < 19650 for r in rows]))


if __name__ == "__main__":
    opps = GROUPS.get(sys.argv[1]) or sys.argv[1].split(",")
    games, t_stop, seed0 = int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
    print("상대: " + " | ".join(o.replace("exp_", "").replace("past_", "").replace("_it71700", "")[:12] for o in opps), flush=True)
    for js in sys.argv[5:]:
        t0 = time.time()
        params = json.loads(js)
        res = fast2.evaluate(BOT, params, opps=opps, games=games, seed0=seed0, t_stop=t_stop)
        cs = [cell(res[o]) for o in opps]
        odq = " ".join(f"{c[4]:.0%}" for c in cs)
        omin = " ".join(f"{c[6]:.0f}" for c in cs)
        omin += " | 교차 시각 " + " ".join(f"{c[7]:.1f}" for c in cs) + " | 상대 강하 " + " ".join(f"{c[8]:.0%}" for c in cs)
        print(" | ".join(f"{c[0]:4.0%}/{c[1]:4.0%}" for c in cs) + f" || 평균 {np.mean([c[0] for c in cs]):.0%}/{np.mean([c[1] for c in cs]):.0%} 최저 {min(c[2] for c in cs):.0f} "
              f"봇실격 {np.mean([c[5] for c in cs]):.0%} | 상대실격 {odq} | 상대최저 {omin}  {js}  [{time.time() - t0:.0f}s]", flush=True)
