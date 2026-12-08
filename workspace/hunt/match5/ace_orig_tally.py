"""교수님 원본 ace 상대 (ace_orig.sh) 집계 -- 우리 = red.  모델마다 출발별 승/패/무 와 끝 방식, 대진 성적, 우리 도주.

    python ace_orig_tally.py
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from gauntlet_c64_viewer import KO, classify  # noqa: E402

B = Path("C:/aircombat-ab/hunt/match5/ace_orig")
LABEL = {"hybF": "후보 F (지금 제출본)", "2024130045_JuyoungKim": "이전 제출본 s68 24,600", "hybG": "후보 G (나란히 = 이전 제출본)", "hybH": "후보 H (나란히 = s68ab 이터 500)", "hybH8": "후보 H8 (나란히 = s68ab 이터 800)", "hybH10": "후보 H10 (나란히 = s68ab 이터 1000)", "hybH23": "후보 H23 (나란히 = s68ab 이터 2300)"}

by = defaultdict(list)
for f in sorted(B.glob("*.txt")):
    t = f.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"wrote (.+\.json)", t)
    if "points (win" not in t or not m:
        print(f"아직 / 실패: {f.name}")
        continue
    by[f.stem.rsplit("_s", 1)[0]].append(json.loads(Path(m.group(1).strip()).read_text(encoding="utf-8")))
for name, ds in by.items():
    sp, how, mt, fled = defaultdict(Counter), Counter(), Counter(), Counter()
    for d in ds:
        for e in d["engagements"]:
            r, h = classify(e)
            s = KO.get(e.get("starts"), "?")
            sp[s][r] += 1
            how[(r, h)] += 1
            if e.get("fled") in ("red", "both"):
                fled[s] += 1
        for x in d.get("matches", []):
            mt[{"red": "W", "blue": "L"}.get(x["winner"], "D")] += 1
    n = sum(sum(c.values()) for c in sp.values())
    W = sum(c["W"] for c in sp.values()); L = sum(c["L"] for c in sp.values()); D = n - W - L
    print(f"\n== {LABEL.get(name, name)}  -- 대진 {mt['W']}승 {mt['L']}패 {mt['D']}무 ({sum(mt.values())} 대진), "
          f"판 {n}: 승 {W} 패 {L} 무 {D}")
    for s in KO.values():
        c = sp.get(s)
        if c:
            print(f"   {s:10s} 승/패/무 {c['W']:2d}/{c['L']:2d}/{c['D']:2d}   우리 도주 {fled[s]}")
    print("   끝 방식: " + "  ".join(f"{r}{h} {v}" for (r, h), v in sorted(how.items())))
