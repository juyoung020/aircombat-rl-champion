#!/bin/bash
# 헌터 스냅샷 평가: 한 시간마다 last.zip 을 떠서 고정 상대(ace · 연습1 · 연습2)와 검증 모델 6 개에게 100 판씩 (결정론).
# 검증 모델은 평가에만 쓴다 (학습 상대 아님).  결과 hunt/h1/eval.txt.  멈추려면 hunt/h1/STOP_EVAL.
cd /c/aircombat-rl-private/student
P="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
T=C:/aircombat-rl-private/templates/project_wvr/players
Z=C:/aircombat-ab/comp/results/round3.zips
H=/c/aircombat-ab/hunt/h1
opps=("ace=ace" "연습1=team:$T/policy_01_share" "연습2=team:$T/policy_02_share")
for z in $Z/*.zip; do opps+=("$(basename $z .zip)=$z"); done
ev() {
  echo "### $1  ($(date +%m-%d\ %H:%M))" >> $H/eval.txt
  PYTHONUTF8=1 "$P" -u my_gauntlet.py $H/snaps/$1.zip --games 50 --procs 4 --opp "${opps[@]}" 2>/dev/null \
    | grep -v "^$\|JSBSim\|startup\|\[JSB" >> $H/eval.txt
}
grep -q "### base_e2" $H/eval.txt 2>/dev/null || ev base_e2
while [ ! -f $H/STOP_EVAL ]; do
  s=$(date +%H%M); cp $H/v2obs/last.zip $H/snaps/h1_$s.zip; ev h1_$s
  while [ $(( $(date +%s) - $(stat -c %Y $H/snaps/h1_$s.zip) )) -lt 3600 ] && [ ! -f $H/STOP_EVAL ]; do sleep 60; done
done
