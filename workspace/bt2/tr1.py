"""한 판의 흐름을 0.5 초 간격으로: python tr1.py '<params>' 상대 시드 [맞바꿈 0|1] [t0] [t1] [간격 스텝]"""
import json
import math
import sys

import numpy as np

import fast2

C = {n: i for i, n in enumerate(fast2.COLS)}

if __name__ == "__main__":
    params = json.loads(sys.argv[1])
    opp, seed = sys.argv[2], int(sys.argv[3])
    sw = bool(int(sys.argv[4])) if len(sys.argv) > 4 else False
    t0 = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
    t1 = float(sys.argv[6]) if len(sys.argv) > 6 else 999.0
    step = int(sys.argv[7]) if len(sys.argv) > 7 else 10
    g = fast2.play((seed, opp, sw, __import__("os").environ.get("BOT", "dv"), params, 999.0, True))
    tr = g["tr"]
    print(opp, seed, sw, g["out"], f"봇 {g['hb']:.2f} 상대 {g['ho']:.2f}", " ".join(f"{e[0]:.1f}:{e[1]}{list(e[2:])}" for e in g["ev"]))
    print("  t | 거리 | 봇: 고도 속도 뱅크 피치 기수 | 상대: 고도 속도 뱅크 피치 기수 | 봇이 본 상대 방위·고각 | 상대가 본 봇 방위·고각 | 사거리 봇/상대 | 체력 봇/상대")
    for row in tr[::step]:
        t = row[C["t"]]
        if not (t0 <= t <= t1):
            continue
        dx, dy = row[C["ox"]] - row[C["bx"]], row[C["oy"]] - row[C["by"]]
        dz = (row[C["oh"]] - row[C["bh"]]) * 0.3048
        r = math.hypot(dx, dy)
        w = lambda a: (a + math.pi) % (2 * math.pi) - math.pi      # noqa: E731
        bb = math.degrees(w(math.atan2(dx, dy) - row[C["bpsi"]]))
        ob = math.degrees(w(math.atan2(-dx, -dy) - row[C["opsi"]]))
        el = math.degrees(math.atan2(dz, r))
        print(f"{t:5.1f} | {r:5.0f} | {row[C['bh']]:6.0f} {row[C['bv']]:4.0f} {math.degrees(row[C['bphi']]):+5.0f} {math.degrees(row[C['bth']]):+5.1f} {math.degrees(row[C['bpsi']]) % 360:4.0f} | "
              f"{row[C['oh']]:6.0f} {row[C['ov']]:4.0f} {math.degrees(row[C['ophi']]):+5.0f} {math.degrees(row[C['oth']]):+5.1f} {math.degrees(row[C['opsi']]) % 360:4.0f} | "
              f"{bb:+6.1f} {el:+5.1f} | {ob:+6.1f} {-el:+5.1f} | {int(row[C['wb']])}/{int(row[C['wo']])} | {row[C['hb']]:.2f}/{row[C['ho']]:.2f}")
