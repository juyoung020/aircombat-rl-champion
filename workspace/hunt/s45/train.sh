#!/bin/bash
# s45 (11-28 사용자: "학습 대상은 45330"): v9q 이터 45,330 (상위 50 더블 라운드 로빈 2 위, 격추승 211) 에서 이어 학습.
#   v9q 와 같은 관측 판 9 · 행동 격자 q27 · MLP [512, 512] · 환경 65,472 · 보상 reward_v10.
#   라이벌 = 상위 50 에서 도주 많은 6 개 (x512 60,000 · 59,000 · k66 90,400 · 103,700 · x512_before_floor 48,230 · x512_4exp 56,270) 뺀 44 개
#            + 교수님 연습1 · 연습2 (46 개 x 약 2 석, 좌석 248).  셀프플레이 최소 1 석 (착취자 사본 5 x 8 = 40 석, 쉬는 착취자 좌석도 셀프로 안 넘김).
#   출발은 교수님 스폰 그대로 (꼬리 배치 끔).
# 죽으면 이어받아 다시 띄운다.  멈추기: s45/STOP
PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
export AIRCOMBAT_ACTION_GRID=q27
export AIRCOMBAT_SWAP_P=0.5
export AIRCOMBAT_FOE_NOTE_DELTAS=1
export AIRCOMBAT_TAIL_START_P=0
export AIRCOMBAT_TAIL_CHASED_P=0.67
export AIRCOMBAT_TAIL_DIST_M=1200,3500
export AIRCOMBAT_EXP_OPP_EACH=8
export AIRCOMBAT_REST_SEATS=999
R=/c/aircombat-ab/hunt/s45
V=/c/aircombat-ab/hunt/reward_v10
cd /c/aircombat-rl-private/student
n=$(ls $R/train_*.log 2>/dev/null | wc -l)
while [ ! -f $R/STOP ]; do
  n=$((n+1))
  echo "== 시작 $n $(date +%m-%d\ %T) --resume s45" | tee -a $R/restarts.txt
  PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=$V/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$V/plugin_v10.py AIRCOMBAT_EXP_REWARD_FILE=$V/exploiters.yaml \
  "$PY" -u C:/aircombat-ab/comp/run_capped.py --team M -- --seed 0 --resume s45 \
    --runs-dir $R --envs 65472 --steps 1000000000000 --v2-net-arch 512,512 --rivals $R/rivals --seats 248 --exp-seats 23 --rival-seats 91 \
    --exploiters mirror_a,mirror_b,cautious,aggro,mirror_c --v1-fixed off --v2-fixed off --bot-seats bt=3,bt2=3 --ace-seats 1 --perm-every off --lr-decay 1.24e9:2e-5 > $R/train_$n.log 2>&1 &
  pid=$!
  tail -n +1 -f --pid=$pid $R/train_$n.log
  wait $pid
  sleep 30
done
