"""수평 접근 길에서 계열 7 상대의 속도 · 뱅크 · 고도 흐름 (가르기 단서 찾기)."""
import math
import sys

import numpy as np

import fast2
import sw

C = {n: i for i, n in enumerate(fast2.COLS)}
if __name__ == "__main__":
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    ts = (12, 14, 16, 18, 19, 20, 21, 22, 23, 24)
    print("상대 | 시각별 속도 평균(최소~최대) ... | 거리 @20 s, @22 s")
    for o in sw.FAM:
        res = fast2.evaluate("dv", {"module": "bt4", "tactic": "level"}, opps=[o], games=games, seed0=63000, t_stop=26.0, trace=True)[o]
        cells = []
        for T in ts:
            v = np.array([g["tr"][T * 20 - 1, C["ov"]] for g in res if len(g["tr"]) >= T * 20])
            cells.append(f"{T}s {v.mean():.0f}({v.min():.0f}~{v.max():.0f})")
        r20 = np.mean([math.hypot(g["tr"][399, C["ox"]] - g["tr"][399, C["bx"]], g["tr"][399, C["oy"]] - g["tr"][399, C["by"]]) for g in res])
        r22 = np.mean([math.hypot(g["tr"][439, C["ox"]] - g["tr"][439, C["bx"]], g["tr"][439, C["oy"]] - g["tr"][439, C["by"]]) for g in res])
        print(f"{o:24s} | " + "  ".join(cells) + f" | {r20:.0f} {r22:.0f}", flush=True)
