#!/bin/bash
# 제출 고르기용 -- 새 대회 규칙 공식 match.py (CPU) 로 s68 최신 스냅샷을 주기적으로 잰다 (12-02 사용자 "제출인데 어떻게든 끌어올려야").
#   대회 공식 출발 (seed0 1,000,000) 1 대진 + 다른 씨앗 4 대진 (seed0 3,000,000) x 검증 상대 6.  결과 한 줄씩 track.txt.
#   멈추기: hunt/match5/STOP_TRACK
H=/c/aircombat-ab/hunt; M=$H/match5; PY="C:/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
EVERY=${TRACK_EVERY_S:-1800}
last=""
while [ ! -f $M/STOP_TRACK ]; do
  z=$(ls -t $H/s68/snaps/s68_it*.zip 2>/dev/null | head -1)
  if [ -n "$z" ] && [ "$z" != "$last" ]; then
    b=$(basename $z .zip); d=$M/players/$b
    if [ ! -f $d/policy.py ]; then
      (cd /c/aircombat-rl-private/student && PYTHONUTF8=1 CUDA_VISIBLE_DEVICES="" "$PY" my_submit.py $z $d > /dev/null 2>&1)
    fi
    bash $M/run_match5.sh $d 1 1000000 > /dev/null 2>&1
    bash $M/run_match5.sh $d 4 3000000 > /dev/null 2>&1
    PYTHONUTF8=1 "$PY" - "$M/out/${b}_n1_s1000000" "$M/out/${b}_n4_s3000000" "$b" >> $M/track.txt <<'PY'
import re, sys, pathlib
def tally(d):
    tot = [0, 0, 0]; sc = {}; mw = ml = md = 0
    for f in sorted(pathlib.Path(d).glob("*.txt")):
        t = f.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r"^\s+(abeam swapped|abeam|chase swapped|chase|head-on)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", t, re.M):
            w, l, d_ = int(m.group(2)), int(m.group(3)), int(m.group(4)) + int(m.group(5))
            s = sc.setdefault(m.group(1), [0, 0, 0]); s[0] += w; s[1] += l; s[2] += d_
            tot[0] += w; tot[1] += l; tot[2] += d_
        mw += len(re.findall(r"match \d+: .*->\s+s68\S* wins", t))
        ml += len(re.findall(r"match \d+: .*->\s+team\S* wins", t))
        md += len(re.findall(r"match \d+: .*->\s+draw", t))
    return tot, sc, (mw, ml, md)
o, osc, om = tally(sys.argv[1]); g, gsc, gm = tally(sys.argv[2])
ko = {"abeam": "나란히", "abeam swapped": "나란히바꿈", "chase": "추격쫓음", "chase swapped": "추격쫓김", "head-on": "정면"}
row = " ".join(f"{ko[k]} {v[0]}/{v[1]}/{v[2]}" for k, v in gsc.items())
print(f"{sys.argv[3]}  공식 출발 승/패/무 {o[0]}/{o[1]}/{o[2]} (대진 {om[0]}승 {om[1]}패 {om[2]}무)  |  다른 씨앗 4 대진 {g[0]}/{g[1]}/{g[2]} (대진 {gm[0]}승 {gm[1]}패 {gm[2]}무)  {row}", flush=True)
PY
    last=$z
  fi
  sleep $EVERY
done
