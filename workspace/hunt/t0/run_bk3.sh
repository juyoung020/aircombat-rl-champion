#!/bin/bash
# T0-3 · T0-2 판정 (11-30): 제출본 -> 다양성 앙상블, 29 상대 x 128 판, 작업 16 개 (메모리), 상대마다 저장 · 이어 돌기
cd /c/aircombat-rl-private/student
P="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
export AIRCOMBAT_ACTION_GRID=q27 PYTHONUTF8=1
T=C:/aircombat-ab/hunt/t0
opps=(C:/aircombat-ab/comp/results/round3.zips/*.zip C:/aircombat-ab/hunt/x512/rivals/*.zip bt2 bt3 bt4)
for m in base78000 ensdiv; do
  "$P" my_buckets.py team:$T/$m "${opps[@]}" --games 64 --procs 16 --json $T/bk_$m.json > $T/bk_$m.txt 2>&1
done
touch /c/aircombat-ab/hunt/t0/BK_DONE
