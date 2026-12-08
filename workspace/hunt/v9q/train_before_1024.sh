#!/bin/bash
# 본학습 v9q (11-24~): 관측 판 9 (정책 94 칸 + 특권 14) + 행동 격자 q27, 몸통 [512, 512], 환경 65,472.
# 시작점 = 66k 증류.  11-25 이터 4880 부터 보상 = reward_v10 (Fable 판 10), 꼬리 배치 끔 (교수님 스폰 100 %).
# 상대 = 자기 리그 + ace + 라이벌 3 (c512_it27000 · 연습1 · 연습2) + 착취자 5.  검증 모델은 넣지 않는다.
# 죽으면 이어받아 다시 띄운다.  멈추기: v9q/STOP
PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
export AIRCOMBAT_ACTION_GRID=q27
export AIRCOMBAT_SWAP_P=0.5
export AIRCOMBAT_FOE_NOTE_DELTAS=1
export AIRCOMBAT_TAIL_START_P=0   # 11-25: 꼬리 배치 끔, 교수님 스폰 100 %
export AIRCOMBAT_TAIL_CHASED_P=0.67
export AIRCOMBAT_TAIL_DIST_M=1200,3500
S=/c/aircombat-ab/hunt/x512
R=/c/aircombat-ab/hunt/v9q
V=/c/aircombat-ab/hunt/reward_v10   # 11-25 Fable 리워드 판 10
cd /c/aircombat-rl-private/student
n=$(ls $R/train_*.log 2>/dev/null | wc -l)
while [ ! -f $R/STOP ]; do
  n=$((n+1))
  if [ -f $R/v9q/last.zip ]; then RUN="--resume v9q"; else rm -rf $R/v9q; RUN="--run v9q --obs-version 9 --bc C:/aircombat-ab/obs9/init/v9_q27_init.zip"; fi
  echo "== 시작 $n $(date +%m-%d\ %T) $RUN" | tee -a $R/restarts.txt
  PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=$V/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$V/plugin_v10.py AIRCOMBAT_EXP_REWARD_FILE=$V/exploiters.yaml \
  "$PY" -u C:/aircombat-ab/comp/run_capped.py --team M -- --seed 0 $RUN \
    --runs-dir $R --envs 65472 --steps 1000000000000 --v2-net-arch 512,512 --rivals $S/rivals --seats 192 --exp-seats 23 --rival-seats 15 --exploiters mirror_a,mirror_b,cautious,aggro,mirror_c --v1-fixed off --v2-fixed off --bot-seats bt=3,bt2=3 --ace-seats 1 > $R/train_$n.log 2>&1 &
  pid=$!
  tail -n +1 -f --pid=$pid $R/train_$n.log
  wait $pid
  sleep 30
done
