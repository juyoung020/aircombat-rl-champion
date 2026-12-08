# 공식 match.py 팀6 결과 집계 (eval_all.sh 와 같은 파서) -- 이름 = 출력 폴더 접두사, 우리 쪽 = red
import re, sys, pathlib
from collections import Counter
base = pathlib.Path("C:/aircombat-ab/hunt/match5/out")
ko = {"abeam": "나란히", "abeam swapped": "나란히바꿈", "chase": "추격(쫓음)", "chase swapped": "추격바꿈(쫓김)", "head-on": "정면"}
def tally(d, me):
    sc, tot, mt, per_opp = {}, Counter(), Counter(), {}
    for f in sorted(d.glob("*.txt")):
        t = f.read_text(encoding="utf-8", errors="replace")
        po = Counter()
        for m in re.finditer(r"^\s+(abeam swapped|abeam|chase swapped|chase|head-on)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", t, re.M):
            s = sc.setdefault(m.group(1), Counter())
            w, l, dd = int(m.group(2)), int(m.group(3)), int(m.group(4)) + int(m.group(5))
            s["W"] += w; s["L"] += l; s["D"] += dd; tot["W"] += w; tot["L"] += l; tot["D"] += dd; po["W"] += w; po["L"] += l; po["D"] += dd
        for m in re.finditer(r"match \d+: .*->\s+(\S+)", t):
            w = m.group(1); mt["W" if w == me else ("D" if w == "draw" else "L")] += 1
        per_opp[f.stem] = po
    return tot, sc, mt, per_opp
for b, me in [a.split(":") for a in sys.argv[1:]]:
    print(f"== {b}")
    for tag in ("n1_s1000000", "n8_s2000000"):
        g, gs, gm, po = tally(base / f"{b}_{tag}", me)
        n = sum(g.values()) or 1
        print(f"  {tag}: 판 {n} 승 {100*g['W']/n:.1f}% 패 {100*g['L']/n:.1f}% 무 {100*g['D']/n:.1f}% | 대진 {gm['W']}승 {gm['L']}패 {gm['D']}무")
        print("    출발별 승/패/무: " + "  ".join(f"{ko[k]} {v['W']}/{v['L']}/{v['D']}" for k, v in gs.items()))
        print("    상대별 승/패/무: " + "  ".join(f"{k[5:]} {v['W']}/{v['L']}/{v['D']}" for k, v in po.items()))
