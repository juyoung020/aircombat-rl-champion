#!/bin/bash
# s68ae 공식 판정 루프 (12-03 19:1x): GPU 검증 (쫓김 패 24 %) 과 공식 match.py (쫓김 패 48 %) 가 크게 달라, 이터 200 마다 공식 판정을 자동으로 돌린다.
#   bash judge_loop.sh   -> hunt/hybrid/judge_s68ae_itN.log, 요약 hunt/s68ae/judge.txt (쫓김 판 승/패/무 + D31 의 쫓김 판만 바꿨을 때 대진 승-패-무)
#   멈추기: hunt/s68ae/STOP_JUDGE
H=/c/aircombat-ab/hunt; PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"; STEP=${JUDGE_STEP:-200}
while [ ! -f $H/s68ae/STOP_JUDGE ]; do
  z=$(ls $H/s68ae/snaps/s68ae_it*.zip 2>/dev/null | sed 's/.*_it\([0-9]*\)\.zip/\1/' | awk -v s=$STEP '$1%s==0' | sort -n | tail -1)
  if [ -n "$z" ] && ! grep -q "^s68ae_it$z " $H/s68ae/judge.txt 2>/dev/null && [ ! -f $H/hybrid/judge_s68ae_it$z.log ]; then
    bash $H/hybrid/spawn_judge.sh $H/s68ae/snaps/s68ae_it$z.zip ahead s68ae_it$z > $H/hybrid/judge_s68ae_it$z.log 2>&1
    cd $H/match5 && PYTHONUTF8=1 "$PY" $H/s68ae/judge_swap.py s68ae_it$z >> $H/s68ae/judge.txt; cd - >/dev/null
  fi
  sleep 60
done
