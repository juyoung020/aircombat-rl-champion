#!/bin/bash
# 헌터 1 학습.  죽으면 이어받아 다시 띄운다 (멈추려면 hunt/h1/STOP 파일을 만든다).
PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
H=/c/aircombat-ab/hunt/h1
cd /c/aircombat-rl-private/student
n=0
while [ ! -f $H/STOP ]; do
  n=$((n+1))
  echo "== 시작 $n $(date +%T)" | tee -a $H/restarts.txt
  PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=$H/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$H/plugin_draw.py \
  AIRCOMBAT_EXP_REWARD_FILE=$H/exploiters.yaml \
  "$PY" -u C:/aircombat-ab/comp/run_capped.py --team H -- --seed 0 --resume v2obs \
    --runs-dir C:/aircombat-ab/hunt/h1 --envs 8160 --steps 50000000000 \
    --ppo-file $H/ppo.json 2>&1 | tee $H/train_$n.log
  [ -f $H/STOP ] && break
  sleep 20
done
