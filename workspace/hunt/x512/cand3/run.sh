#!/bin/bash
# x512 제출 후보 비교: 옛 최고 구간 (38,900~39,300) 대 이어 학습 최고 구간 (50,800~51,200), 상대마다 100 판.  결과 cand3/eval100.txt
cd /c/aircombat-rl-private/student
T=C:/aircombat-rl-private/templates/project_wvr/players; Z=C:/aircombat-ab/comp/results/round3.zips; P=C:/aircombat-ab/hunt/val_past
opps=("ace=ace" "연습1=team:$T/policy_01_share" "연습2=team:$T/policy_02_share")
for z in $Z/*.zip; do opps+=("$(basename $z .zip)=$z"); done
opps+=("x512_50100=$P/past_x512_it50100.zip" "h1_2147=$P/past_h1_2147.zip" "h1_final=$P/past_h1_final.zip" "c512_19200=C:/aircombat-ab/hunt/c512/snaps/c512_it19200.zip")
OUT=/c/aircombat-ab/hunt/x512/cand3/eval100.txt; : > $OUT
for it in "$@"; do
  z=/c/aircombat-ab/hunt/x512/snaps/x512_it$it.zip; [ -f $z ] || continue
  echo "### x512_it$it" >> $OUT
  PYTHONUTF8=1 "/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe" -u my_gauntlet.py $z --games 50 --seed0 82000 --procs 5 --opp "${opps[@]}" 2>/dev/null | grep --line-buffered -v "^$\|JSBSim\|startup\|\[JSB" >> $OUT
done
echo "끝" >> $OUT
