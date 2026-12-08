#!/bin/bash
# 비교용 p512 (11-21, 사용자 "둘 다 해 보면서 뭐가 더 빠른지 학습 속도"): **이산 PPO** -- d512 (DQN) 와 같은 조건.
# 관측 판 8, 몸통 512 x 2, 환경 32,768, 보상 = d512 와 같은 파일, 상대 = 리그 (자기 사본 + ace), 착취자 · 라이벌 없음.
PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
S=/c/aircombat-ab/hunt/p512
cd /c/aircombat-rl-private/student
n=$(ls $S/train_*.log 2>/dev/null | wc -l)
while [ ! -f $S/STOP ]; do
  n=$((n+1))
  if [ -f $S/v2obs/last.zip ]; then RUN="--resume v2obs"; else rm -rf $S/v2obs; RUN="--run v2obs --obs-version 8"; fi
  echo "== 시작 $n $(date +%m-%d\ %T) $RUN" | tee -a $S/restarts.txt
  PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=$S/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$S/plugin_x.py \
  "$PY" -u C:/aircombat-ab/comp/run_capped.py --team M -- --seed 0 $RUN \
    --runs-dir $S --envs 32736 --steps 1000000000000 --v2-net-arch 512,512 --exploiters "" --v1-fixed off --v2-fixed off > $S/train_$n.log 2>&1 &
  pid=$!
  tail -n +1 -f --pid=$pid $S/train_$n.log
  wait $pid
  sleep 30
done
