#!/bin/bash
# 쫓김 판 기록 -- 모델 x 상대 x 씨앗 묶음, 6 개씩 동시 (CPU)
D=/c/aircombat-ab/hunt/chase_probe; PY="C:/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
cd /c/aircombat-rl-private/templates/project_wvr
declare -A M=([sub]=C:/aircombat-ab/hunt/match5/players/s68_it24600 [ca1]=C:/aircombat-ab/hunt/hybrid/ft_chase_ahead_final)
for m in sub ca1; do for o in teamC_energy teamC_headon teamB_turnfight; do for s in 2000000:8 3000000:8; do
  out=$D/${m}_${o}_${s%%:*}.npz; [ -f $out ] && continue
  PYTHONUTF8=1 PYTHONPATH="" CUDA_VISIBLE_DEVICES="" "$PY" $D/probe.py ${M[$m]} C:/aircombat-ab/comp/pack/$o $out ${s%%:*} ${s##*:} > $D/${m}_${o}_${s%%:*}.log 2>&1 &
  while [ $(jobs -r | wc -l) -ge 6 ]; do sleep 2; done
done; done; done
wait; echo "끝 $(date +%T)"
