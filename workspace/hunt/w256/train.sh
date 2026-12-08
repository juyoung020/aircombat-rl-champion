#!/bin/bash
# 본학습 w256 (11-19 19:4x~ 처음부터, 사용자 결정 "256 으로 다시 올려"): 몸통 [256, 256], 관측 판 6, 무작위 초기화, 환경 65,472.
# 보상 (w128 마지막과 같다) = 승패 1 · 피해 0.5/0.5 · 무승부 -0.5 · 사각 사격 가점 0.2 + plugin_pos.py (위치 우위 · 앞서면 지키기 · 선회율 반영 선착 조준(원뿔 안까지) · 위협 회피 하강).  착취자 = 정면돌격 · 첫교차회피 · 선회전 · 거북이.  과거 모델은 hunt/val_past (검증 전용).
# 상대 = 자기 리그 + ace + 착취자 넷 (exploiters.yaml: 정면 돌격 · 치고 빠지기 · 선회전 · 거북이).  검증 모델은 라이벌로 넣지 않는다 (검증 전용).
# 죽으면 이어받아 다시 띄운다.  멈추기: w256/STOP
PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
S=/c/aircombat-ab/hunt/w256
cd /c/aircombat-rl-private/student
n=$(ls $S/train_*.log 2>/dev/null | wc -l)
while [ ! -f $S/STOP ]; do
  n=$((n+1))
  if [ -f $S/v2obs/last.zip ]; then RUN="--resume v2obs"; else rm -rf $S/v2obs; RUN="--run v2obs --obs-version 6"; fi
  echo "== 시작 $n $(date +%m-%d\ %T) $RUN" | tee -a $S/restarts.txt
  PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=$S/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$S/plugin_pos.py AIRCOMBAT_EXP_REWARD_FILE=$S/exploiters.yaml \
  "$PY" -u C:/aircombat-ab/comp/run_capped.py --team M -- --seed 0 $RUN \
    --runs-dir $S --envs 65472 --steps 50000000000 --v2-net-arch 256,256 --v1-fixed off --v2-fixed off > $S/train_$n.log 2>&1 &
  # 🔴 학습은 로그 파일에만 쓰고 창은 따라 읽기만 한다 (11-19: `| tee` 로 콘솔에 바로 쓰다 창이 출력을 안 받아 주자
  # print 에서 막혀 학습이 통째로 멈췄다 -- py-spy 로 train_gpu.py 의 print 줄에서 멈춘 것을 봤다).
  pid=$!
  tail -n +1 -f --pid=$pid $S/train_$n.log
  wait $pid
  sleep 30
done
