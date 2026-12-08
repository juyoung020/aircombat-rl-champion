"""공식 64 상대 대진에서 지금 제출본 (hybD31) 의 쫓김 판만 <모델> 결과로 바꾼 대진 승-패-무 (같은 씨앗이라 판 단위로 바꿔 넣을 수 있다)."""
import json, re, sys
from pathlib import Path
from collections import Counter, defaultdict
sys.path.insert(0, ".")
from gauntlet_c64_viewer import classify
def load(m):
    out = {}
    for f in Path("gauntlet_c64", m).glob("*.txt"):
        t = f.read_text(encoding="utf-8", errors="replace"); mm = re.search(r"wrote (.+\.json)", t)
        if "points (win" in t and mm: out[f.stem] = json.loads(Path(mm.group(1).strip()).read_text(encoding="utf-8"))
    return out
nm = sys.argv[1]; A, B = load("hybD31"), load(nm); common = sorted(set(A) & set(B))
g = Counter(); how = Counter(); mt = Counter()
for o in common:
    sw = {}
    for e in B[o]["engagements"]:
        if e["starts"] == "chase swapped":
            r, h = classify(e); sw[(e["match"], e["seed"])] = r; g[r] += 1; how[r + h] += 1
    m = defaultdict(list)
    for e in A[o]["engagements"]:
        r, _ = classify(e)
        if e["starts"] == "chase swapped": r = sw.get((e["match"], e["seed"]), r)
        m[e["match"]].append(r)
    for rs in m.values():
        w, l = rs.count("W"), rs.count("L"); mt["W" if w > l else "L" if l > w else "D"] += 1
print(f"{nm} 상대 {len(common)}  쫓김 판 {g['W']}/{g['L']}/{g['D']}  D31 에 넣으면 대진 {mt['W']}-{mt['L']}-{mt['D']} (지금 307-0-13)  끝: "
      + " ".join(f"{k} {v}" for k, v in sorted(how.items())))
