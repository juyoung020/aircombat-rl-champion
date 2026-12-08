#!/bin/bash
# T0-1 · T0-2 (11-30): 좌우 대칭 · 앙상블 대 기준 -- 교수님 CPU 환경 (my_h2h, 결정론), 검증 상대 29 개 x 64 판, 같은 시드
cd /c/aircombat-rl-private/student
P="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
export AIRCOMBAT_ACTION_GRID=q27
T=C:/aircombat-ab/hunt/t0; OUT=/c/aircombat-ab/hunt/t0/h2h
opps=(C:/aircombat-ab/comp/results/round3.zips/*.zip C:/aircombat-ab/hunt/x512/rivals/*.zip bt2 bt3 bt4)
for o in "${opps[@]}"; do
  for m in base78000 base78100 tta78000 ens3 ens3tta; do
    f=$OUT/${m}__$(basename $o .zip).txt
    [ -s $f ] && grep -q "^  전체" $f && continue
    PYTHONUTF8=1 "$P" my_h2h.py team:$T/$m $o --games 32 --procs 30 --deterministic > $f 2>&1
  done
done
touch $OUT/DONE
