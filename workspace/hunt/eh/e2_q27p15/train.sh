#!/bin/bash
# 착취자 출력층 실험 (11-30 사용자, 자가대전 0 석 -- 메인하고만): s68 이터 8,200 몸통에서 출발, 행동 머리만 바꿈 (e2_q27p15), 얼린 s68 (이터 8,200) 만 노린다.
# 보상 = Main 과 같은 판 10.5.  다섯 실험이 같은 환경 수 · 시간 · 학습률 · 경로 (torch, 융합 끔).  멈추기: STOP
PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
export AIRCOMBAT_ACTION_GRID='h=-30,-15,-3.5,-2.5,-1,0,1,2.5,3.5,15,30;v=-20,0,20'
export AIRCOMBAT_CONTINUOUS=0
export AIRCOMBAT_ENT_TARGET=0.62
export AIRCOMBAT_SWAP_P=0.5
export AIRCOMBAT_FOE_NOTE_DELTAS=1
export AIRCOMBAT_TAIL_START_P=0
export AIRCOMBAT_LOSS_ADV_W=1
export AIRCOMBAT_NORM_FREEZE=1
export AIRCOMBAT_RIVAL_BF16=1
export AIRCOMBAT_SYM_KL=0
export AIRCOMBAT_AUX_PRIV=1
export AIRCOMBAT_NO_SELF=1   # 착취자는 얼린 Main 하고만 (자가대전 0 석)
R=/c/aircombat-ab/hunt/eh/e2_q27p15
V=/c/aircombat-ab/hunt/reward_v105
cd /c/aircombat-rl-private/student
k=$(ls $R/train_*.log 2>/dev/null | wc -l)
while [ ! -f $R/STOP ]; do
  k=$((k+1))
  if [ -f $R/e2_q27p15/last.zip ]; then SRC="--resume e2_q27p15"; else SRC="--run e2_q27p15 --obs-version 11 --bc C:/aircombat-ab/hunt/eh/init_e2_q27p15.zip"; fi
  echo "== 시작 $k $(date +%m-%d\ %T) $SRC" >> $R/restarts.txt
  PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=$V/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$V/plugin_v10.py   "$PY" -u C:/aircombat-ab/comp/run_capped.py --team M15 -- --seed 0 $SRC     --runs-dir $R --envs 8192 --n-steps 96 --steps 1000000000000 --v2-net-arch 512,512 --rivals /c/aircombat-ab/hunt/eh/rivals     --seats 64 --rival-seats 64 --exploiters "" --n-epochs 2 --ace-seats 0     --log-envs 64 --v1-fixed off --v2-fixed off --perm-every off --no-v2-fused --no-v2-precision     --lr-decay 1:5e-5 > $R/train_$k.log 2>&1 &
  pid=$!
  wait $pid
  sleep 30
done
