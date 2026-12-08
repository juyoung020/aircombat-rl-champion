#!/bin/bash
# 본학습 m512 (11-19 09:10~ 다시 새로, 사용자 결정): 몸통 [512, 512], 관측 판 6, 무작위 초기화에서 새로, 환경 65,472.  (00:00~09:05 무승부 벌점 없던 판은 old_nodraw/)
# 보상 = 팀 C energy 보상 바탕 + 원뿔 맨 끝(리드각 22 ~ 30 도) 사격 강화 + 무승부 -0.5 (reward.yaml + plugin_edge.py).
# 상대 = 자기 리그 + ace + 착취자 넷 (exploiters.yaml: 정면 돌격 · 치고 빠지기 · 선회전 · 거북이, 11-19 12:1x 부터).  검증 모델은 라이벌로 넣지 않는다 (검증 전용).
# 죽으면 이어받아 다시 띄운다.  멈추기: m512/STOP
PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
S=/c/aircombat-ab/hunt/m512
cd /c/aircombat-rl-private/student
n=$(ls $S/train_*.log 2>/dev/null | wc -l)
while [ ! -f $S/STOP ]; do
  n=$((n+1))
  if [ -f $S/v2obs/last.zip ]; then RUN="--resume v2obs"; else rm -rf $S/v2obs; RUN="--run v2obs --obs-version 6"; fi
  echo "== 시작 $n $(date +%m-%d\ %T) $RUN" | tee -a $S/restarts.txt
  PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=$S/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$S/plugin_edge.py AIRCOMBAT_EXP_REWARD_FILE=$S/exploiters.yaml \
  "$PY" -u C:/aircombat-ab/comp/run_capped.py --team M -- --seed 0 $RUN \
    --runs-dir $S --envs 65472 --steps 50000000000 --v2-net-arch 512,512 --v1-fixed off --v2-fixed off 2>&1 | tee $S/train_$n.log
  sleep 30
done
