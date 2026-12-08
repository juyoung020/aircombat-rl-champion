#!/bin/bash
# T0-2 판정 · T0-3 (11-30): 제출본 대 앙상블 3 벌, 검증 상대 29 개 x 128 판 (시드 64 x 좌석 2), 판마다 기록 + 패 · 무 유형
cd /c/aircombat-rl-private/student
P="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
export AIRCOMBAT_ACTION_GRID=q27 PYTHONUTF8=1
T=C:/aircombat-ab/hunt/t0
opps=(C:/aircombat-ab/comp/results/round3.zips/*.zip C:/aircombat-ab/hunt/x512/rivals/*.zip bt2 bt3 bt4)
for m in base78000 ensdiv; do
  [ -s $T/bk_$m.json ] && continue
  "$P" my_buckets.py team:$T/$m "${opps[@]}" --games 64 --procs 16 --json $T/bk_$m.json > $T/bk_$m.txt 2>&1
done
touch $T/BK_DONE
