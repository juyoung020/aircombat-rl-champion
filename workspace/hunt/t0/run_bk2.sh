#!/bin/bash
# 제출본 버킷 실행이 끝나면 (bk_base78000.json) 다양성 앙상블 (78,000 + v10pbt 65,000) 을 같은 조건으로
cd /c/aircombat-rl-private/student
P="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
export AIRCOMBAT_ACTION_GRID=q27 PYTHONUTF8=1
T=C:/aircombat-ab/hunt/t0
until [ -s /c/aircombat-ab/hunt/t0/bk_base78000.json ]; do sleep 20; done
opps=(C:/aircombat-ab/comp/results/round3.zips/*.zip C:/aircombat-ab/hunt/x512/rivals/*.zip bt2 bt3 bt4)
"$P" my_buckets.py team:$T/ensdiv "${opps[@]}" --games 64 --procs 16 --json $T/bk_ensdiv.json > $T/bk_ensdiv.txt 2>&1
touch /c/aircombat-ab/hunt/t0/BK_DONE
