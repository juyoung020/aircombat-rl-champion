"""수평 접근을 박고 66,010 과 붙여, 상대 속도 (20 · 22 초) · 강하 여부와 결과의 관계를 본다."""
import sys

import numpy as np

import fast2

C = {n: i for i, n in enumerate(fast2.COLS)}
if __name__ == "__main__":
    opp = sys.argv[1] if len(sys.argv) > 1 else "past_x512_it66010"
    games = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    res = fast2.evaluate("dv", {"module": "bt6", "tactic": "level"}, opps=[opp], games=games, seed0=64500, t_stop=50.0, trace=True)[opp]
    rows = []
    for g in res:
        tr = g["tr"]
        rows.append((tr[399, C["ov"]], tr[439, C["ov"]], tr[:, C["oh"]].min(), g["hb"] - g["ho"]))
    a = np.array(rows)
    print(opp, len(a), "판 | 앞섬", f"{np.mean(a[:, 3] > 0.01):.0%}", "뒤짐", f"{np.mean(a[:, 3] < -0.01):.0%}")
    for lo, hi in ((0, 510), (510, 520), (520, 530), (530, 545), (545, 999)):
        m = (a[:, 1] >= lo) & (a[:, 1] < hi)
        if m.any():
            print(f"  22 초 속도 {lo}~{hi}: {m.sum():3d} 판, 앞섬 {np.mean(a[m, 3] > 0.01):.0%} 뒤짐 {np.mean(a[m, 3] < -0.01):.0%} 같음 {np.mean(abs(a[m, 3]) <= 0.01):.0%}, 상대 최저 고도 평균 {a[m, 2].mean():.0f}, 내려간 판 {np.mean(a[m, 2] < 19650):.0%}")
    d = a[:, 2] < 19650
    for flag in (False, True):
        m = d == flag
        if m.any():
            print(f"  상대가 {'내려감' if flag else '안 내려감'}: {m.sum()} 판, 앞섬 {np.mean(a[m, 3] > 0.01):.0%} 뒤짐 {np.mean(a[m, 3] < -0.01):.0%}, 22 초 속도 {a[m, 1].mean():.0f} ({a[m, 1].min():.0f}~{a[m, 1].max():.0f})")
