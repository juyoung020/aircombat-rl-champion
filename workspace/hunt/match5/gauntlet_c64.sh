#!/bin/bash
# 넓은 공식 검증 (12-03 사용자 "53 계열 + 팀6 6 개 + 교수님이 준 7 개 로 평가") -- 교수님 match.py (CPU), seed0 4,000,000 (고를 때 안 쓴 씨앗), 상대마다 5 대진.
#   상대 64 = 상위 300 코사인 0.98 무리 대표 51 (players_c53, 판 10 · 판 6 대표 둘은 변환기 미지원이라 뺌) + 팀6 6 + 교수님 봇 5 (circler · pursuit · lead · ace · evader) + 연습1 · 연습2
#   bash gauntlet_c64.sh <우리 팀 폴더> [...]      결과: match5/gauntlet_c64/<이름>/<상대>.txt (+ --out 판별 기록 JSON, txt 끝 "wrote" 줄), 집계 gauntlet_c64_tally.py · 뷰어 gauntlet_c64_viewer.py
H=/c/aircombat-ab/hunt; PY="C:/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"; W=C:/aircombat-rl-private/templates/project_wvr
N=${GN:-5}; S0=${GS0:-4000000}; PAR=${GPAR:-12}
OPPS="$(ls -d $H/match5/players_c53/c*/ | sed 's:/$::' | tr '\n' ' ')
C:/aircombat-ab/comp/pack/teamA_aggro C:/aircombat-ab/comp/pack/teamA_turtle C:/aircombat-ab/comp/pack/teamB_hitrun C:/aircombat-ab/comp/pack/teamB_turnfight C:/aircombat-ab/comp/pack/teamC_energy C:/aircombat-ab/comp/pack/teamC_headon
circler pursuit lead ace evader $W/players/policy_01_share $W/players/policy_02_share"
cd $W
for opp in $OPPS; do              # 상대마다 우리 모델들을 번갈아 (뷰어에 두 모델이 같이 채워진다)
  for me in "$@"; do
    O=$H/match5/gauntlet_c64/$(basename $me); mkdir -p $O
    f=$O/$(basename $opp).txt
    grep -q "points (win" $f 2>/dev/null && continue
    PYTHONUTF8=1 CUDA_VISIBLE_DEVICES="" "$PY" match.py --red "$me" --blue "$opp" --n $N --seed0 $S0 --out > $f 2>&1 &
    while [ $(jobs -r | wc -l) -ge $PAR ]; do sleep 2; done
  done
done
wait; echo "끝 $(date +%T)"
