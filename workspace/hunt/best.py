"""eval.txt 에서 스냅샷마다 검증 점수를 뽑고 가장 좋은 것을 고른다.
점수 = 검증 모델 6 개 상대 (승 - 패) 합.  자격 = ace 승 >= 99, 연습1 · 연습2 승 > 패.
    python best.py [eval.txt ...]
"""
import re, sys
FIX = ("ace", "연습1", "연습2")
rows = []
for f in sys.argv[1:] or [r"C:/aircombat-ab/hunt/h1/eval.txt"]:
    cur = None
    for line in open(f, encoding="utf-8"):
        if line.startswith("### "):
            cur = {"name": line.split()[1], "opp": {}}; rows.append(cur)
        m = re.match(r"\s+(\S+)\s+.*\((\d+) : (\d+)\)", line)
        if m and cur is not None:
            cur["opp"][m[1]] = (int(m[2]), int(m[3]))
print(f"{'스냅샷':16s} {'자격':4s} {'검증점수':>6s}  {'최악 검증':18s}  고정(ace/연습1/연습2)")
best = None
for r in rows:
    o = r["opp"]
    if len(o) < 9: continue
    val = {k: v for k, v in o.items() if k not in FIX}
    score = sum(w - l for w, l in val.values())
    worst = min(val, key=lambda k: val[k][0] - val[k][1])
    ok = o["ace"][0] >= 99 and all(o[k][0] > o[k][1] for k in FIX[1:])
    print(f"{r['name']:16s} {'O' if ok else 'X':4s} {score:+6d}  {worst:12s}{val[worst][0]:3d}:{val[worst][1]:<3d}  "
          + "  ".join(f"{o[k][0]}:{o[k][1]}" for k in FIX))
    if ok and (best is None or score > best[1]): best = (r["name"], score)
print("최고:", best)
