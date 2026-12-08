"""상대가 내려가는 판과 안 내려가는 판을 가르는 조건 찾기: python modes.py '<params>' 상대 [games] [seed0]"""
import json
import math
import sys

import numpy as np

import fast2

C = {n: i for i, n in enumerate(fast2.COLS)}
w = lambda a: (a + math.pi) % (2 * math.pi) - math.pi      # noqa: E731

if __name__ == "__main__":
    params = json.loads(sys.argv[1])
    opp = sys.argv[2]
    res = fast2.evaluate("dv", params, opps=[opp], games=int(sys.argv[3]) if len(sys.argv) > 3 else 8, seed0=int(sys.argv[4]) if len(sys.argv) > 4 else 62000, t_stop=50.0, trace=True)[opp]
    rows = []
    for g in res:
        tr = g["tr"]
        t = tr[:, C["t"]]
        r = np.hypot(tr[:, C["ox"]] - tr[:, C["bx"]], tr[:, C["oy"]] - tr[:, C["by"]])
        i0 = int(np.argmin(r))
        dove = tr[max(0, i0 - 160):i0 + 20, C["oh"]].min() < 19650
        rec = dict(dove=dove, lead=g["hb"] - g["ho"], sw=g["swapped"], seed=g["seed"], tp=t[i0])
        for dt in (-9, -7, -6, -5, -4):
            j = i0 + dt * 20
            if j < 0:
                continue
            x = tr[j]
            dx, dy = x[C["bx"]] - x[C["ox"]], x[C["by"]] - x[C["oy"]]
            rec[dt] = dict(r=r[j], bh=x[C["bh"]], bv=x[C["bv"]], ov=x[C["ov"]], bphi=math.degrees(x[C["bphi"]]), ophi=math.degrees(x[C["ophi"]]),
                           ob=math.degrees(w(math.atan2(dx, dy) - x[C["opsi"]])), bb=math.degrees(w(math.atan2(-dx, -dy) - x[C["bpsi"]])),
                           bth=math.degrees(x[C["bth"]]), cross=math.degrees(w(x[C["bpsi"]] - x[C["opsi"]] - math.pi)))
        rows.append(rec)
    print(json.dumps(params, ensure_ascii=False), opp)
    print("시드 맞바꿈 | 상대 강하 | 체력 차 | 교차 시각 | -7 s: 거리 봇고도 봇뱅크 봇피치 봇이 본 방위 / 상대가 본 방위 상대뱅크 상대속도 | -5 s: 같은 것")
    for rec in sorted(rows, key=lambda q: q["dove"]):
        s = f"{rec['seed']} {'s' if rec['sw'] else ' '} | {'내려감' if rec['dove'] else '안 내려감'} | {rec['lead']:+.2f} | {rec['tp']:5.1f} |"
        for dt in (-9, -7, -5):
            if dt in rec:
                q = rec[dt]
                s += f" {q['r']:5.0f} {q['bh']:6.0f} {q['bphi']:+5.0f} {q['bth']:+5.1f} {q['bb']:+6.1f} / {q['ob']:+6.1f} {q['ophi']:+5.0f} {q['ov']:4.0f} |"
        print(s)
    for flag in (False, True):
        sel = [q for q in rows if q["dove"] == flag]
        if sel:
            print(f"{'내려감' if flag else '안 내려감'} {len(sel)} 판: 체력 차 평균 {np.mean([q['lead'] for q in sel]):+.3f}, 앞섬 {np.mean([q['lead'] > 0.01 for q in sel]):.0%}, 맞바꿈 비율 {np.mean([q['sw'] for q in sel]):.0%}, "
                  + ", ".join(f"{dt}s: 봇고도 {np.mean([q[dt]['bh'] for q in sel if dt in q]):.0f} 상대가 본 봇 방위 {np.mean([abs(q[dt]['ob']) for q in sel if dt in q]):.1f} 봇이 본 상대 {np.mean([abs(q[dt]['bb']) for q in sel if dt in q]):.1f}" for dt in (-9, -7, -5)))
