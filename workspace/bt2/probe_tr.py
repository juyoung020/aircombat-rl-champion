"""한 판 교차 전후: python probe_tr.py 모드 상대 시드 맞바꿈"""
import math, sys
import numpy as np
import fast2, probe_run as P
C = {n: i for i, n in enumerate(fast2.COLS)}
m, o, seed, sw = sys.argv[1], sys.argv[2], int(sys.argv[3]), bool(int(sys.argv[4]))
g = fast2.play((seed, o, sw, "pr", dict(P.BASE, probe=m), 55.0, True))
tr = g["tr"]; t = tr[:, C["t"]]
r = np.hypot(tr[:, C["ox"]] - tr[:, C["bx"]], tr[:, C["oy"]] - tr[:, C["by"]])
i0 = int(np.argmin(r))
print(m, o, seed, sw, "교차", round(float(t[i0]), 1), "ev", g["ev"], "체력 봇", round(g["hb"], 2), "상대", round(g["ho"], 2))
def off(x, a, b):   # a 기체 기수에서 b 까지 각 (3 차원)
    dx, dy = x[C[b+"x"]] - x[C[a+"x"]], x[C[b+"y"]] - x[C[a+"y"]]
    dz = (x[C[b+"h"]] - x[C[a+"h"]]) * 0.3048
    psi, th = x[C[a+"psi"]], x[C[a+"th"]]
    f = np.array([math.sin(psi) * math.cos(th), math.cos(psi) * math.cos(th), math.sin(th)])
    v = np.array([dx, dy, dz]); return math.degrees(math.acos(max(-1, min(1, f @ v / np.linalg.norm(v)))))
print(" t-교차 | 거리 | 상대: 뱅크 피치 고도 속도 기수->봇각 | 봇: 뱅크 피치 고도 속도 기수->상대각 | 사거리 상대/봇")
for j in range(max(0, i0 - 200), min(len(tr), i0 + 6), 10):
    x = tr[j]
    print(f" {(j - i0) / 20:+5.1f} | {r[j]:5.0f} | {math.degrees(x[C['ophi']]):+5.0f} {math.degrees(x[C['oth']]):+5.1f} {x[C['oh']]:6.0f} {x[C['ov']]:4.0f} {off(x,'o','b'):5.1f} | "
          f"{math.degrees(x[C['bphi']]):+5.0f} {math.degrees(x[C['bth']]):+5.1f} {x[C['bh']]:6.0f} {x[C['bv']]:4.0f} {off(x,'b','o'):5.1f} | {int(x[C['wo']])}/{int(x[C['wb']])}")
