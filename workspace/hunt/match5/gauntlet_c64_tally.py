# 64 상대 공식 검증 집계 -- python gauntlet_c64_tally.py <이름 A> <이름 B>   (match5/gauntlet_c64/<이름>/*.txt, 같은 상대끼리)
import re, sys, pathlib
from collections import Counter
base = pathlib.Path("C:/aircombat-ab/hunt/match5/gauntlet_c64")
ko = {"abeam": "나란히", "abeam swapped": "나란히바꿈", "chase": "쫓음", "chase swapped": "쫓김", "head-on": "정면"}
def grp(o):
    if o.startswith("team"): return "팀6"
    if o.startswith("c") and o[1:4].isdigit(): return "무리대표51"
    return "교수님7"
def read(name):
    out = {}
    for f in sorted((base / name).glob("*.txt")):
        t = f.read_text(encoding="utf-8", errors="replace")
        if "points (win" not in t: continue
        m = re.search(r"^\s+total\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", t, re.M)
        mt = Counter("W" if w == name else ("D" if w == "draw" else "L") for w in re.findall(r"match \d+: .*->\s+(\S+)", t))
        sp = {ko[x[0]]: (int(x[1]), int(x[2]), int(x[3]) + int(x[4])) for x in re.findall(r"^\s+(abeam swapped|abeam|chase swapped|chase|head-on)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", t, re.M)}
        out[f.stem] = (int(m[1]), int(m[2]), int(m[3]) + int(m[4]), mt, sp)
    return out
a, b = sys.argv[1], sys.argv[2]
A, B = read(a), read(b)
opps = sorted(set(A) & set(B))
print(f"공통 상대 {len(opps)} 개 (못 끝난 상대: {sorted(set(A) ^ set(B))})")
for gname in ("전체", "팀6", "무리대표51", "교수님7"):
    sel = [o for o in opps if gname == "전체" or grp(o) == gname]
    for nm, D in ((a, A), (b, B)):
        g, mt, sp = Counter(), Counter(), {}
        for o in sel:
            w, l, d, m, s = D[o]; g["W"] += w; g["L"] += l; g["D"] += d; mt.update(m)
            for k, v in s.items():
                c = sp.setdefault(k, Counter()); c["W"] += v[0]; c["L"] += v[1]; c["D"] += v[2]
        n = sum(g.values()) or 1
        print(f"  {gname:8s} {nm:14s} 상대 {len(sel):2d} · {n:4d} 판  승 {100*g['W']/n:5.1f}% 패 {100*g['L']/n:5.1f}% 무 {100*g['D']/n:5.1f}% | 대진 {mt['W']}승 {mt['L']}패 {mt['D']}무")
        if gname == "전체":
            print("      출발별 승/패/무: " + "  ".join(f"{k} {v['W']}/{v['L']}/{v['D']}" for k, v in sp.items()))
print("\n대진에서 진 상대 (B 기준):")
for o in opps:
    if B[o][3]["L"] or A[o][3]["L"]:
        print(f"  {o:46s} {a}: {A[o][0]}/{A[o][1]}/{A[o][2]} 대진 {A[o][3]['W']}-{A[o][3]['L']}-{A[o][3]['D']}   {b}: {B[o][0]}/{B[o][1]}/{B[o][2]} 대진 {B[o][3]['W']}-{B[o][3]['L']}-{B[o][3]['D']}")
