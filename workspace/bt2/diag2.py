"""교차 전후를 들여다본다: python diag2.py '<params json>' 상대 [games] [seed0]
판마다 한 줄 + 교차 시각 기준 평균 흐름."""
import json
import sys

import numpy as np

import fast2

C = {n: i for i, n in enumerate(fast2.COLS)}

if __name__ == "__main__":
    params = json.loads(sys.argv[1])
    opp = sys.argv[2]
    games = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    seed0 = int(sys.argv[4]) if len(sys.argv) > 4 else 60000
    res = fast2.evaluate("dv", params, opps=[opp], games=games, seed0=seed0, trace=True)[opp]
    print(json.dumps(params, ensure_ascii=False), opp)
    prof = {}
    for g in res:
        tr = g["tr"]
        t = tr[:, C["t"]]
        r = np.hypot(tr[:, C["ox"]] - tr[:, C["bx"]], tr[:, C["oy"]] - tr[:, C["by"]])
        i0 = int(np.argmin(r))
        dho = np.diff(tr[:, C["ho"]], prepend=1.0)
        dhb = np.diff(tr[:, C["hb"]], prepend=1.0)
        hit_o = t[dho < 0]      # 상대가 맞은 시각 (봇이 쏨)
        hit_b = t[dhb < 0]
        print(f"시드 {g['seed']} {'맞바꿈' if g['swapped'] else '      '} {str(g['out']):5s} 체력 봇 {g['hb']:.2f} 상대 {g['ho']:.2f} | 최근접 {r[i0]:5.0f} m @ {t[i0]:5.1f}s "
              f"고도 봇 {tr[i0, C['bh']]:6.0f} 상대 {tr[i0, C['oh']]:6.0f} | 봇이 맞힘 {len(hit_o):2d} 틱 ({hit_o.min() if len(hit_o) else 0:.1f}~{hit_o.max() if len(hit_o) else 0:.1f}) "
              f"상대가 맞힘 {len(hit_b):2d} 틱 ({hit_b.min() if len(hit_b) else 0:.1f}~{hit_b.max() if len(hit_b) else 0:.1f}) | 봇 최저 {g['bmin']:.0f} 상대 최저 {g['omin']:.0f} 끝 {g['t']:.0f}s")
        for dt in range(-14, 5):
            j = i0 + dt * 20
            if 0 <= j < len(t):
                prof.setdefault(dt, []).append((r[j], tr[j, C["bh"]], tr[j, C["oh"]], abs(np.degrees(tr[j, C["bphi"]])), abs(np.degrees(tr[j, C["ophi"]])),
                                                tr[j, C["bv"]], tr[j, C["ov"]], np.degrees(tr[j, C["bth"]]), np.degrees(tr[j, C["oth"]]), tr[j, C["wb"]], tr[j, C["wo"]],
                                                tr[j, C["hb"]], tr[j, C["ho"]]))
    print("교차 기준 [s] | 거리 | 고도 봇 · 상대 | |뱅크| 봇 · 상대 | 속도 봇 · 상대 | 피치 봇 · 상대 | 사거리 안 봇 · 상대 | 체력 봇 · 상대")
    for dt in sorted(prof):
        m = np.mean(prof[dt], axis=0)
        print(f"  {dt:+3d} | {m[0]:6.0f} | {m[1]:6.0f} {m[2]:6.0f} | {m[3]:4.0f} {m[4]:4.0f} | {m[5]:4.0f} {m[6]:4.0f} | {m[7]:+5.1f} {m[8]:+5.1f} | {m[9]:.2f} {m[10]:.2f} | {m[11]:.2f} {m[12]:.2f}")
