#!/bin/bash
# 본학습 d512 (11-21 오후~, 사용자 "이산 DQN 으로 학습해 보고 싶다", "DQN 으로 GPU 로"): `gpu/train_dqn.py` -- Double DQN, n=8, gamma 0.999,
# 관측 판 8, Q 망 512 x 2 tanh -> 9 칸 (x512 와 같은 모양 · 같은 저장 꼴), 환경 32,768, 재생 200 만, 배치 16,384 x 2, epsilon 1 -> 0.05 (10 만 환경 스텝).
# 상대 = ace 2 칸 + 자기 사본 6 칸 (100 이터마다 풀에 넣고 최근 30).  보상 = c512 와 같다 (reward.yaml + plugin_x.py).  검증 모델은 학습에 안 쓴다.
# 죽으면 이어받는다.  멈추기: d512/STOP
PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
S=/c/aircombat-ab/hunt/d512
cd /c/aircombat-rl-private/student
n=$(ls $S/train_*.log 2>/dev/null | wc -l)
while [ ! -f $S/STOP ]; do
  n=$((n+1))
  if [ -f $S/v2obs/last.zip ]; then RES="--resume"; else RES=""; fi
  echo "== 시작 $n $(date +%m-%d\ %T) $RES" | tee -a $S/restarts.txt
  PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=$S/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$S/plugin_x.py \
  "$PY" -u gpu/train_dqn.py --run-dir $S --template C:/aircombat-ab/hunt/val_past/past_x512_it50100.zip $RES \
    --envs 32768 --replay 2000000 --batch 16384 --updates 2 --learn-start 300000 --eps-steps 100000 \
    --iter-steps 50 --snap-every 100 --pool 30 > $S/train_$n.log 2>&1 &
  pid=$!
  tail -n +1 -f --pid=$pid $S/train_$n.log
  wait $pid
  sleep 30
done
