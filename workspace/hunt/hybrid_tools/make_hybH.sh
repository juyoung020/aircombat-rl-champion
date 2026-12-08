#!/bin/bash
# 후보 H (12-03 사용자 "지금 500 이터 학습한 거 제출하는 게 나을 듯"): 나란히 = s68ab 이터 500 (제출본 24,600 에서 나란히만 이어 학습),
#   쫓음 · 쫓김 · 정면 = 후보 F 그대로.  s68ab_it500 사본이 생기면 만들고 -> 행동 일치 검사 -> 원본 ace 100 판 -> 64 상대 공식 대진.
H=/c/aircombat-ab/hunt; PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
Z=$H/s68ab/snaps/s68ab_it500.zip
until [ -f $Z ]; do sleep 15; done; sleep 5
echo "== $(date +%T) $Z 생김 -> 후보 H 만들기"
cd /c/aircombat-rl-private/student
export AIRCOMBAT_ACTION_GRID="$(cat $H/sft/grid_s68_it24600.txt)"
rm -rf $H/hybrid/hybH
PYTHONUTF8=1 "$PY" my_submit_hybrid.py $(cygpath -m $Z) C:/aircombat-ab/hunt/sft/chase_behind/snaps/chase_behind_final.zip \
  C:/aircombat-ab/hunt/sft/chase_ahead_hit/snaps/chase_ahead_hit_final.zip C:/aircombat-ab/hunt/sft/headon/snaps/headon_final.zip \
  C:/aircombat-ab/hunt/hybrid/hybH 2>&1 | tail -8
echo "== $(date +%T) 행동 일치 검사 (ace)"
PYTHONUTF8=1 "$PY" my_submit_hybrid_check.py C:/aircombat-ab/hunt/hybrid/hybH ace 2>&1 | tail -4
cd $H/match5
echo "== $(date +%T) 원본 ace 100 판"
bash ace_orig.sh C:/aircombat-ab/hunt/hybrid/hybH
PYTHONUTF8=1 "$PY" ace_orig_tally.py 2>&1 | grep -A8 "후보"
echo "== $(date +%T) 64 상대 공식 대진"
GPAR=12 bash gauntlet_c64.sh C:/aircombat-ab/hunt/hybrid/hybH
PYTHONUTF8=1 "$PY" gauntlet_c64_tally.py hybF hybH 2>&1 | head -12
echo "== $(date +%T) 끝"
