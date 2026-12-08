#!/bin/bash
# 본학습 c512 (11-20 밤~ 처음부터, 사용자 결정 "연속으로 바꾸고 새로 학습, PPO"): **연속 행동** [-1,1] x 2 (기수 x30 deg · 속도 x20 kt,
# 교수님 continuous 모드), 대각 가우시안 PPO (log_std 처음 -0.5, ENT_TARGET 0.0), 관측 판 8, 몸통 [512, 512], 환경 65,472.
# 보상 = x512 마지막 그대로 (reward.yaml + plugin_x.py: 무승부 -0.5 · 사각 사격 · 위치 우위 · 앞서면 지키기 · 선착 조준 · 아래로 · 다시 붙기 ·
# 후반 압박 · 고도 바닥 감점 · 슬라이스).  착취자 = 압박돌격 · 반격거북이 · 정면저격 (exploiters.yaml).  라이벌 = 교수님 연습1 · 연습2.
# 검증 모델은 학습 상대로 넣지 않는다.  죽으면 이어받아 다시 띄운다.  멈추기: c512/STOP
PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
S=/c/aircombat-ab/hunt/c512
cd /c/aircombat-rl-private/student
n=$(ls $S/train_*.log 2>/dev/null | wc -l)
while [ ! -f $S/STOP ]; do
  n=$((n+1))
  if [ -f $S/v2obs/last.zip ]; then RUN="--resume v2obs"; else rm -rf $S/v2obs; RUN="--run v2obs --obs-version 8"; fi
  echo "== 시작 $n $(date +%m-%d\ %T) $RUN" | tee -a $S/restarts.txt
  PYTHONUTF8=1 AIRCOMBAT_CONTINUOUS=1 AIRCOMBAT_REWARD_FILE=$S/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$S/plugin_x.py AIRCOMBAT_EXP_REWARD_FILE=$S/exploiters.yaml \
  "$PY" -u C:/aircombat-ab/comp/run_capped.py --team M -- --seed 0 $RUN \
    --runs-dir $S --envs 65472 --steps 1000000000000 --v2-net-arch 512,512 --rivals C:/aircombat-ab/hunt/x512/rivals --rival-seats 4 --exploiters mirror_a,mirror_b,cautious,aggro --v1-fixed off --v2-fixed off > $S/train_$n.log 2>&1 &
  # 학습은 로그 파일에만 쓰고 창은 따라 읽기만 한다 (`| tee` 로 콘솔에 쓰면 창이 막힐 때 학습이 print 에서 멈춘다)
  pid=$!
  tail -n +1 -f --pid=$pid $S/train_$n.log
  wait $pid
  sleep 30
done
