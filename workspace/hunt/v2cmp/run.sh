#!/bin/bash
# V2 계열 vs 제출본 -- 대회 환경(my_h2h, 결정론) 으로 검증 상대 전부와 64 판씩 (11-30)
cd /c/aircombat-rl-private/student
P="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
H=/c/aircombat-ab/hunt; OUT=$H/v2cmp
opps=(/c/aircombat-ab/comp/results/round3.zips/*.zip $H/x512/rivals/*.zip)
for m in $H/x512/rivals/v2_last.zip $H/x512/rivals/v2_170B.zip $H/x512/rivals/v2exp_aggro.zip /c/aircombat-ab/e2/last_keep.zip $H/s65/snaps/s65_it78000.zip; do
  tag=$(basename $(dirname $m))_$(basename $m .zip)
  for o in "${opps[@]}"; do
    f=$OUT/${tag}__$(basename $o .zip).txt
    [ -s $f ] && continue
    PYTHONUTF8=1 "$P" my_h2h.py $m $o --games 32 --procs 16 --deterministic > $f 2>&1
  done
done
touch $OUT/DONE
