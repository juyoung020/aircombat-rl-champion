#!/bin/bash
# 같은 학습 시간의 c512 (연속) 대 x512 (이산) 선회 비교: turn_use.py (검증 6 상대 36 판, 실제 수평 선회율 · 한계 90 % 이상 시간 · 속도).
#   turn_compare.sh <시간>
H=$1; P="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
cd /c/aircombat-rl-private/student
for R in c512 x512; do
  it=$(python /c/aircombat-ab/hunt/at_time.py /c/aircombat-ab/hunt/$R/v2obs $H | tail -1 | grep -o '[0-9]*$')
  z=$(ls /c/aircombat-ab/hunt/$R/snaps/${R}_it*.zip | sed 's/.*_it\([0-9]*\)\.zip/\1 &/' | awk -v t=$it '{d=$1-t; if(d<0)d=-d; print d, $2}' | sort -n | head -1 | cut -d' ' -f2)
  echo "== $R  학습 $H 시간 (이터 $it) -> $(basename $z)"
  PYTHONUTF8=1 "$P" C:/aircombat-ab/hunt/turn_use.py "$(cygpath -m $z)" 2>&1 | grep -v -E "JSB|^$|Warning" | tail -13
done
