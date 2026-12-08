#!/bin/bash
# 나란히 담당만 s68ab 사본으로 바꾼 하이브리드 (나머지 = 후보 F / 지금 제출본 H 와 같은 쫓음 · 쫓김 · 정면) -> 행동 일치 검사 -> 원본 ace 100 판 -> 64 상대 공식 대진
#   bash make_hyb_abeam.sh <이터> <이름>      (12-03 사용자 "나란히만 바꿔서 재는 게 맞지")
#   결과: hunt/hybrid/<이름> (+ .json), match5/ace_orig/<이름>_s*.txt, match5/gauntlet_c64/<이름>/*.txt.  비교 기준은 hybH (나란히 = 이터 500, 지금 제출본)
IT=${1:?이터}; NM=${2:?이름}
H=/c/aircombat-ab/hunt; PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
Z=$H/s68ab/snaps/s68ab_it$IT.zip
until [ -f $Z ]; do sleep 15; done
echo "== $(date +%T) $NM: 나란히 = $Z"
cd /c/aircombat-rl-private/student
export AIRCOMBAT_ACTION_GRID="$(cat $H/sft/grid_s68_it24600.txt)"
rm -rf $H/hybrid/$NM
PYTHONUTF8=1 "$PY" my_submit_hybrid.py $(cygpath -m $Z) C:/aircombat-ab/hunt/sft/chase_behind/snaps/chase_behind_final.zip \
  C:/aircombat-ab/hunt/sft/chase_ahead_hit/snaps/chase_ahead_hit_final.zip C:/aircombat-ab/hunt/sft/headon/snaps/headon_final.zip \
  C:/aircombat-ab/hunt/hybrid/$NM 2>&1 | tail -3
PYTHONUTF8=1 "$PY" my_submit_hybrid_check.py C:/aircombat-ab/hunt/hybrid/$NM ace 2>&1 | tail -2
cd $H/match5
bash ace_orig.sh C:/aircombat-ab/hunt/hybrid/$NM
echo "== $(date +%T) $NM 원본 ace 끝"
GPAR=${GPAR:-6} bash gauntlet_c64.sh C:/aircombat-ab/hunt/hybrid/$NM
echo "== $(date +%T) $NM 64 상대 끝"
