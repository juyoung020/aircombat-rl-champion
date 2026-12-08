"""상대 모델이 교차 전에 내는 명령을 스텝마다: python cmds.py 상대 시드 맞바꿈 [교차 전 몇 초부터]"""
import math, os, sys
import numpy as np
import fast2
C = {n: i for i, n in enumerate(fast2.COLS)}
opp, seed, sw = sys.argv[1], int(sys.argv[2]), bool(int(sys.argv[3]))
back = float(sys.argv[4]) if len(sys.argv) > 4 else 9.0
g = fast2.play((seed, opp, sw, os.environ.get("BOT", "dv"), {"module": "my_bt3"}, 60.0, True))
tr = g["tr"]
r = np.hypot(tr[:, C["ox"]] - tr[:, C["bx"]], tr[:, C["oy"]] - tr[:, C["by"]])
i0 = int(np.argmin(r))
print(opp, seed, sw, "교차", tr[i0, C["t"]], "체력 봇", g["hb"], "상대", g["ho"])
print("  t-교차 | 거리 | 상대: 명령[도] 속도명령 | 뱅크 피치 고도 속도 | 봇 고도 | 상대가 본 봇 방위 고각 | 사거리 상대/봇")
for j in range(max(0, i0 - int(back * 20)), min(len(tr), i0 + 10), 2):
    x = tr[j]
    dx, dy = x[C["bx"]] - x[C["ox"]], x[C["by"]] - x[C["oy"]]
    ob = math.degrees(math.atan2(math.sin(math.atan2(dx, dy) - x[C["opsi"]]), math.cos(math.atan2(dx, dy) - x[C["opsi"]])))
    el = math.degrees(math.atan2((x[C["bh"]] - x[C["oh"]]) * 0.3048, r[j]))
    print(f"  {(j - i0) / 20:+5.1f} | {r[j]:5.0f} | {x[C['ocmd']]:+6.1f} {x[C['odv']]:+4.0f} | {math.degrees(x[C['ophi']]):+5.0f} {math.degrees(x[C['oth']]):+5.1f} {x[C['oh']]:6.0f} {x[C['ov']]:4.0f} | {x[C['bh']]:6.0f} | {ob:+6.1f} {el:+5.1f} | {int(x[C['wo']])}/{int(x[C['wb']])}")
