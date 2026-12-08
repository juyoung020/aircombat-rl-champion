#!/bin/bash
# 본학습 w64 (11-19 14:1x~ 처음부터, 사용자 결정 "64 로 교체"): 몸통 [64, 64], 관측 판 6, 무작위 초기화, 환경 65,472.
# 보상 (w512 와 같다) = 승패 1 · 피해 0.5/0.5 · 무승부 -0.5 · 1.5 km 안 사각 사격 가점 0.2 (reward.yaml + plugin_win.py).  과거 모델은 hunt/val_past (검증 전용).
# 상대 = 자기 리그 + ace + 착취자 넷 (exploiters.yaml: 정면 돌격 · 치고 빠지기 · 선회전 · 거북이).  검증 모델은 라이벌로 넣지 않는다 (검증 전용).
# 죽으면 이어받아 다시 띄운다.  멈추기: w64/STOP
PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
S=/c/aircombat-ab/hunt/w64
cd /c/aircombat-rl-private/student
n=$(ls $S/train_*.log 2>/dev/null | wc -l)
while [ ! -f $S/STOP ]; do
  n=$((n+1))
  if [ -f $S/v2obs/last.zip ]; then RUN="--resume v2obs"; else rm -rf $S/v2obs; RUN="--run v2obs --obs-version 6"; fi
  echo "== 시작 $n $(date +%m-%d\ %T) $RUN" | tee -a $S/restarts.txt
  PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=$S/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$S/plugin_win.py AIRCOMBAT_EXP_REWARD_FILE=$S/exploiters.yaml \
  "$PY" -u C:/aircombat-ab/comp/run_capped.py --team M -- --seed 0 $RUN \
    --runs-dir $S --envs 65472 --steps 50000000000 --v2-net-arch 64,64 --v1-fixed off --v2-fixed off 2>&1 | tee $S/train_$n.log
  sleep 30
done
