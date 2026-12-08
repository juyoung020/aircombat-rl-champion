#!/bin/bash
# 실행 평가: 30 분마다 (EVAL_EVERY 초) <실행폴더>/v2obs/last.zip 을 떠서 ace · 연습1 · 연습2 · 검증 모델 6 개 · 과거 모델(hunt/val_past)과 100 판씩 (결정론).
# 사용: eval_run.sh <실행폴더> <이름>.  결과 <실행폴더>/eval.txt, 스냅샷 <실행폴더>/snaps.  멈추기: <실행폴더>/STOP_EVAL
D=$1; NAME=$2
cd /c/aircombat-rl-private/student
P="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
T=C:/aircombat-rl-private/templates/project_wvr/players
Z=C:/aircombat-ab/comp/results/round3.zips
mkdir -p $D/snaps
opps=("ace=ace" "연습1=team:$T/policy_01_share" "연습2=team:$T/policy_02_share")
for z in $Z/*.zip; do opps+=("$(basename $z .zip)=$z"); done
for z in /c/aircombat-ab/hunt/val_past/*.zip; do opps+=("$(basename $z .zip)=$z"); done
while [ ! -f $D/STOP_EVAL ]; do
  s=$(date +%m%d_%H%M); cp $D/v2obs/last.zip $D/snaps/${NAME}_$s.zip
  echo "### ${NAME}_$s  ($(date +%m-%d\ %H:%M))" >> $D/eval.txt
  PYTHONUTF8=1 "$P" -u my_gauntlet.py $D/snaps/${NAME}_$s.zip --games 50 --procs ${EVAL_PROCS:-24} --opp "${opps[@]}" 2>/dev/null \
    | grep -v "^$\|JSBSim\|startup\|\[JSB" >> $D/eval.txt
  while [ $(( $(date +%s) - $(stat -c %Y $D/snaps/${NAME}_$s.zip) )) -lt ${EVAL_EVERY:-1800} ] && [ ! -f $D/STOP_EVAL ]; do sleep 60; done
done
