#!/bin/bash
# 넓은 검증 (12-03 사용자 "팀 6 명만이 아니라 전체적으로") -- 교수님 공식 match.py (CPU), 우리 모델마다 상대 27 개 x 5 대진 (seed0 4,000,000 -- 고를 때 안 쓴 씨앗)
#   bash gauntlet.sh <우리 팀 폴더> [...]      결과: match5/gauntlet/<우리 이름>/<상대>.txt , 요약 gauntlet_tally.py
H=/c/aircombat-ab/hunt; PY="C:/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"; W=C:/aircombat-rl-private/templates/project_wvr
N=${GN:-5}; S0=${GS0:-4000000}; PAR=${GPAR:-10}
OPPS="C:/aircombat-ab/comp/pack/teamA_aggro C:/aircombat-ab/comp/pack/teamA_turtle C:/aircombat-ab/comp/pack/teamB_hitrun C:/aircombat-ab/comp/pack/teamB_turnfight C:/aircombat-ab/comp/pack/teamC_energy C:/aircombat-ab/comp/pack/teamC_headon
C:/aircombat-ab/hunt/ext_models/ext_team ace $W/players/policy_01_share $W/players/policy_02_share $H/match5/players/s65_it78000_submitted
$(ls -d $H/match5/players/sw_* | tr '\n' ' ') $H/match5/players/x_e2 $H/match5/players/x_s65_79500 $H/match5/players/x_k66_91900"
cd $W
for me in "$@"; do
  O=$H/match5/gauntlet/$(basename $me); mkdir -p $O
  for opp in $OPPS; do
    f=$O/$(basename $opp).txt
    grep -q "points (win" $f 2>/dev/null && continue
    PYTHONUTF8=1 CUDA_VISIBLE_DEVICES="" "$PY" match.py --red "$me" --blue "$opp" --n $N --seed0 $S0 > $f 2>&1 &
    while [ $(jobs -r | wc -l) -ge $PAR ]; do sleep 2; done
  done
done
wait; echo "끝 $(date +%T)"
