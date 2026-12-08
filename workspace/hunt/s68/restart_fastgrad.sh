#!/bin/bash
# 12-02 사용자 "착취자 잡는 데 너무 오래 걸린다 -- 졸업을 빨리, 빨리 배워야": live.json exp_rest_opp_w (학습 중 바꾸는 고리) 를 싣기 위한 재시작 1 번.
set -u
R=/c/aircombat-ab/hunt/s68
log_now() { ls -t $R/train_*.log | head -1; }
bash $R/restart.sh
grep -n "EXP_REST_OPP_W\|EXP_RELEASE_LOSS" $R/train.sh | cut -c1-120
t1=$(date +%s); sleep 30
while [ $(( $(date +%s) - t1 )) -lt 480 ]; do
  sleep 15; L=$(log_now)
  if grep -a -q -i "out of memory\|CUDA error\|Traceback" $L 2>/dev/null; then echo "오류"; grep -a -i -m5 "out of memory\|CUDA error\|Error" $L | cut -c1-200; exit 1; fi
  [ $(grep -a -c "steps  it" $L 2>/dev/null) -ge 3 ] && break
done
L=$(log_now); echo "$(date +%T) $L"
grep -a "쉬는 착취자 사본 무게\|휴식 풀림 = " $L | tail -2 | cut -c1-400
grep -a "좌석표:" $L | tail -1 | cut -c1-300
grep -a "steps  it" $L | tail -1 | cut -c1-200
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
