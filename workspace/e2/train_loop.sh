#!/bin/bash
# 본학습 (e2/v2obs 이어받기, 기본 보상 = 승패만, 기본 리그).  죽으면 이어받아 다시 띄운다.  멈추기: e2/STOP
PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
D=/c/aircombat-ab/e2
ENVS=${1:-65472}
cd /c/aircombat-rl-private/student
n=$(ls $D/train_main_*.log 2>/dev/null | wc -l)
while [ ! -f $D/STOP ]; do
  n=$((n+1))
  echo "== 시작 $n $(date +%T) envs $ENVS" | tee -a $D/restarts.txt
  PYTHONUTF8=1 "$PY" -u C:/aircombat-ab/comp/run_capped.py --team M -- --seed 0 --resume v2obs \
    --runs-dir C:/aircombat-ab/e2 --envs $ENVS --steps 50000000000 2>&1 | tee $D/train_main_$n.log
  [ -f $D/STOP ] && break
  sleep 30
done
