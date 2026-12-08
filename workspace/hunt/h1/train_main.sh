#!/bin/bash
# 본학습 (11-18 22:50~): 헌터 1 실행을 원래 크기(환경 65,472)로 이어간다.
# 보상 = 검증에서 가장 좋았던 헌터 보상 (승패 + 무승부 · 동시 -0.5), 착취자 성향은 exploiters.yaml.
# 죽으면 이어받아 다시 띄운다.  멈추기: hunt/h1/STOP
PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
H=/c/aircombat-ab/hunt/h1
cd /c/aircombat-rl-private/student
n=$(ls $H/train_main_*.log 2>/dev/null | wc -l)
while [ ! -f $H/STOP ] && [ $(date +%s) -lt ${AIRCOMBAT_DEADLINE:-9999999999} ]; do
  n=$((n+1))
  echo "== 본학습 시작 $n $(date +%m-%d\ %T) envs ${ENVS:-65472}" | tee -a $H/restarts.txt
  PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=$H/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$H/plugin_draw.py \
  AIRCOMBAT_EXP_REWARD_FILE=$H/exploiters.yaml \
  "$PY" -u C:/aircombat-ab/comp/run_capped.py --team ${TEAM:-M} -- --seed 0 --resume v2obs \
    --runs-dir C:/aircombat-ab/hunt/h1 --envs ${ENVS:-65472} --steps 50000000000 \
    --ppo-file $H/ppo.json 2>&1 | tee $H/train_main_$n.log
  sleep 30
done
