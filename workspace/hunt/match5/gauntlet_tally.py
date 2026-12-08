# 넓은 검증 집계 -- python gauntlet_tally.py <이름 A> <이름 B>  (match5/gauntlet/<이름>/*.txt, 같은 상대끼리)
import re, sys, pathlib
from collections import Counter
base = pathlib.Path("C:/aircombat-ab/hunt/match5/gauntlet")
def read(name):
    out = {}
    for f in sorted((base / name).glob("*.txt")):
        t = f.read_text(encoding="utf-8", errors="replace")
        if "points (win" not in t: continue
        m = re.search(r"^\s+total\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", t, re.M)
        mt = Counter("W" if w == name else ("D" if w == "draw" else "L") for w in re.findall(r"match \d+: .*->\s+(\S+)", t))
        out[f.stem] = (int(m[1]), int(m[2]), int(m[3]) + int(m[4]), mt)
    return out
a, b = sys.argv[1], sys.argv[2]
A, B = read(a), read(b)
opps = sorted(set(A) & set(B))
ta, tb, ma, mb = Counter(), Counter(), Counter(), Counter()
print(f"{'상대':34s} {a:>22s} {b:>22s}   (판 승/패/무 · 대진 승-패-무)")
for o in opps:
    x, y = A[o], B[o]
    for t, v in ((ta, x), (tb, y)):
        t["W"] += v[0]; t["L"] += v[1]; t["D"] += v[2]
    ma.update(x[3]); mb.update(y[3])
    mark = "  ▲" if (y[0] - y[1]) > (x[0] - x[1]) else ("  ▼" if (y[0] - y[1]) < (x[0] - x[1]) else "")
    print(f"{o:34s} {x[0]:3d}/{x[1]:2d}/{x[2]:2d} {x[3]['W']}-{x[3]['L']}-{x[3]['D']:<6} {y[0]:3d}/{y[1]:2d}/{y[2]:2d} {y[3]['W']}-{y[3]['L']}-{y[3]['D']}{mark}")
n = sum(ta.values()) or 1
print(f"\n합계 (상대 {len(opps)} 개, {n} 판)")
for nm, t, m in ((a, ta, ma), (b, tb, mb)):
    print(f"  {nm:24s} 판 승 {t['W']} ({100*t['W']/n:.1f}%) 패 {t['L']} ({100*t['L']/n:.1f}%) 무 {t['D']} ({100*t['D']/n:.1f}%) | 대진 {m['W']}승 {m['L']}패 {m['D']}무")
