#!/bin/bash
# 새 대회 규칙 (12-01 밤) 공식 match.py 로 우리 모델 x 검증 상대 6 -- CPU 만, 상대마다 프로세스 하나 (병렬)
#   bash run_match5.sh <우리 팀 폴더> <패스 수 (1 = 공식 5 판)> [seed0 (기본 공식 1000000)]
RED=$1; N=${2:-1}; S0=${3:-1000000}
PY="C:/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
W=C:/aircombat-rl-private/templates/project_wvr
OUT=C:/aircombat-ab/hunt/match5/out/$(basename $RED)_n${N}_s${S0}
mkdir -p $OUT
cd $W
for T in teamA_aggro teamA_turtle teamB_hitrun teamB_turnfight teamC_energy teamC_headon; do
  if grep -q "points (win" $OUT/$T.txt 2>/dev/null; then continue; fi
  # 한꺼번에 6 개면 가중치 읽다 MemoryError (커밋 한도) -- 2 개씩
  PYTHONUTF8=1 CUDA_VISIBLE_DEVICES="" "$PY" match.py --red "$RED" --blue C:/aircombat-ab/comp/pack/$T --n $N --seed0 $S0 > $OUT/$T.txt 2>&1 &
  while [ $(jobs -r | wc -l) -ge 1 ]; do sleep 2; done
done
wait
for T in teamA_aggro teamA_turtle teamB_hitrun teamB_turnfight teamC_energy teamC_headon; do echo "=== $T"; grep -A12 "starts" $OUT/$T.txt | grep -v "^$"; done
