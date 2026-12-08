#!/bin/bash
# 새 대회 규칙 (12-01 밤) 으로 후보 모델 전부를 교수님 공식 match.py 로 -- 누가 제일 잘 싸우나 (12-02 사용자).
#   모델마다: 대회 공식 출발 1 대진 (seed0 1,000,000) + 다른 씨앗 8 대진 (seed0 2,000,000) x 검증 상대 6 = 270 판.
#   이미 잰 것은 건너뛴다 (out/<이름>_n8_s2000000 에 6 상대 다 있으면).  결과 순위: rank.txt
H=/c/aircombat-ab/hunt; M=$H/match5; PY="C:/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
mkdir -p $M/players
# 제출본 s65 78,000 (교수님 형식 폴더 그대로)
[ -f $M/players/s65_it78000_submitted/policy.py ] || cp -r "/c/aircombat-rl-private/templates/project_wvr/players/2024130045_JuyoungKim" $M/players/s65_it78000_submitted
CANDS="s65_it78000_submitted s68_it8400_team6_99 s68_it20000 s68_it22000 s68_it23000 s68_it24000 s68_it24600 s68_it24900 s68_it25600 s68_it26000 s68_it26400"
for b in $CANDS; do
  d=$M/players/$b
  if [ ! -f $d/policy.py ]; then
    z=$H/s68/snaps/$b.zip
    (cd /c/aircombat-rl-private/student && PYTHONUTF8=1 CUDA_VISIBLE_DEVICES="" "$PY" my_submit.py $z $d > /dev/null 2>&1)
  fi
  done6() { [ $(grep -l "points (win" $M/out/${b}_$1/*.txt 2>/dev/null | wc -l) -ge 6 ]; }
  done6 n1_s1000000 || bash $M/run_match5.sh $d 1 1000000 > /dev/null 2>&1
  done6 n8_s2000000 || bash $M/run_match5.sh $d 8 2000000 > /dev/null 2>&1
  echo "$(date +%T) $b 끝"
done
PYTHONUTF8=1 "$PY" - $CANDS > $M/rank.txt <<'PY'
import re, sys, pathlib
from collections import Counter
base = pathlib.Path("C:/aircombat-ab/hunt/match5/out")
def tally(d):
    sc, tot, mt = {}, Counter(), Counter()
    for f in sorted(d.glob("*.txt")):
        t = f.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r"^\s+(abeam swapped|abeam|chase swapped|chase|head-on)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", t, re.M):
            s = sc.setdefault(m.group(1), Counter())
            w, l, dd = int(m.group(2)), int(m.group(3)), int(m.group(4)) + int(m.group(5))
            s["W"] += w; s["L"] += l; s["D"] += dd; tot["W"] += w; tot["L"] += l; tot["D"] += dd
        for m in re.finditer(r"match \d+: .*->\s+(\S+)", t):
            w = m.group(1); mt["W" if w.startswith(("s6", "2024")) else ("D" if w == "draw" else "L")] += 1
    return tot, sc, mt
ko = {"abeam": "나란히", "abeam swapped": "나란히바꿈", "chase": "추격(쫓음)", "chase swapped": "추격바꿈(쫓김)", "head-on": "정면"}
rows = []
for b in sys.argv[1:]:
    o, _, om = tally(base / f"{b}_n1_s1000000")
    g, gs, gm = tally(base / f"{b}_n8_s2000000")
    n = sum(g.values()) or 1
    pts = 2 * (om["W"] + gm["W"]) + (om["D"] + gm["D"])          # 대진 승점 (승 2 · 무 1)
    rows.append((pts, g["W"] / n, -g["L"] / n, b, o, om, g, gm, gs, n))
rows.sort(reverse=True)
print("# 새 대회 규칙 공식 match.py -- 대진 승점 (공식 1 + 다른 씨앗 8 대진, x 상대 6) 순")
for pts, wr, nlr, b, o, om, g, gm, gs, n in rows:
    per = " ".join(f"{ko[k]} {v['W']}/{v['L']}/{v['D']}" for k, v in gs.items())
    print(f"{b:24s} 승점 {pts:3d} | 공식 출발 대진 {om['W']}승 {om['L']}패 {om['D']}무 (판 {o['W']}/{o['L']}/{o['D']}) | 다른 씨앗 {n} 판 승 {100*g['W']//n}% 패 {100*g['L']//n}% 무 {100*g['D']//n}% (대진 {gm['W']}/{gm['L']}/{gm['D']}) | {per}")
PY
cat $M/rank.txt
