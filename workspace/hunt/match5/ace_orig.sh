#!/bin/bash
# 교수님 원본 ace (aircombat_gym 그대로, 고도 고정 없음) 상대 넓게 (12-03 사용자 "교수님 ace 한테 진다고? 고도 고정 풀고 돌려봐야").
#   bash ace_orig.sh <우리 폴더> [...]   상대 ace, 씨앗 5,000,000 · 5,100,000 · 5,200,000 · 5,300,000 에서 5 대진씩 = 20 대진 (100 판)
#   결과 match5/ace_orig/<이름>_s<씨앗>.txt (+ --out 판별 기록 JSON), 집계 ace_orig_tally.py
PY="C:/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"; W=C:/aircombat-rl-private/templates/project_wvr; O=/c/aircombat-ab/hunt/match5/ace_orig
cd $W
for me in "$@"; do
  for s in 5000000 5100000 5200000 5300000; do
    PYTHONUTF8=1 CUDA_VISIBLE_DEVICES="" "$PY" match.py --red "$me" --blue ace --n 5 --seed0 $s --out > $O/$(basename $me)_s$s.txt 2>&1 &
  done
done
wait; echo "끝 $(date +%T)"
