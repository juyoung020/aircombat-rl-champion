#!/bin/bash
# 착취자 출력층 실험 (11-30 사용자, 자가대전 0 석 -- 메인하고만): s68 이터 8,200 몸통에서 출발, 행동 머리만 바꿈 (e5_dense), 얼린 s68 (이터 8,200) 만 노린다.
# 보상 = Main 과 같은 판 10.5.  다섯 실험이 같은 환경 수 · 시간 · 학습률 · 경로 (torch, 융합 끔).  멈추기: STOP
PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
export AIRCOMBAT_ACTION_GRID='h=-30,-29.5,-29,-28.5,-28,-27.5,-27,-26.5,-26,-25.5,-25,-24.5,-24,-23.5,-23,-22.5,-22,-21.5,-21,-20.5,-20,-19.5,-19,-18.5,-18,-17.5,-17,-16.5,-16,-15.5,-15,-14.5,-14,-13.5,-13,-12.5,-12,-11.5,-11,-10.5,-10,-9.5,-9,-8.5,-8,-7.5,-7,-6.5,-6,-5.5,-5,-4.5,-4,-3.5,-3,-2.5,-2,-1.5,-1,-0.5,0,0.5,1,1.5,2,2.5,3,3.5,4,4.5,5,5.5,6,6.5,7,7.5,8,8.5,9,9.5,10,10.5,11,11.5,12,12.5,13,13.5,14,14.5,15,15.5,16,16.5,17,17.5,18,18.5,19,19.5,20,20.5,21,21.5,22,22.5,23,23.5,24,24.5,25,25.5,26,26.5,27,27.5,28,28.5,29,29.5,30;v=-20,-15,-10,-5,0,5,10,15,20'
export AIRCOMBAT_CONTINUOUS=0
export AIRCOMBAT_ENT_TARGET=0.94
export AIRCOMBAT_SWAP_P=0.5
export AIRCOMBAT_FOE_NOTE_DELTAS=1
export AIRCOMBAT_TAIL_START_P=0
export AIRCOMBAT_LOSS_ADV_W=1
export AIRCOMBAT_NORM_FREEZE=1
export AIRCOMBAT_RIVAL_BF16=1
export AIRCOMBAT_SYM_KL=0
export AIRCOMBAT_AUX_PRIV=1
export AIRCOMBAT_NO_SELF=1   # 착취자는 얼린 Main 하고만 (자가대전 0 석)
R=/c/aircombat-ab/hunt/eh/e5_dense
V=/c/aircombat-ab/hunt/reward_v105
cd /c/aircombat-rl-private/student
k=$(ls $R/train_*.log 2>/dev/null | wc -l)
while [ ! -f $R/STOP ]; do
  k=$((k+1))
  if [ -f $R/e5_dense/last.zip ]; then SRC="--resume e5_dense"; else SRC="--run e5_dense --obs-version 11 --bc C:/aircombat-ab/hunt/eh/init_e5_dense.zip"; fi
  echo "== 시작 $k $(date +%m-%d\ %T) $SRC" >> $R/restarts.txt
  PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=$V/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$V/plugin_v10.py   "$PY" -u C:/aircombat-ab/comp/run_capped.py --team M15 -- --seed 0 $SRC     --runs-dir $R --envs 8192 --n-steps 96 --steps 1000000000000 --v2-net-arch 512,512 --rivals /c/aircombat-ab/hunt/eh/rivals     --seats 64 --rival-seats 64 --exploiters "" --n-epochs 2 --ace-seats 0     --log-envs 64 --v1-fixed off --v2-fixed off --perm-every off --no-v2-fused --no-v2-precision     --lr-decay 1:5e-5 > $R/train_$k.log 2>&1 &
  pid=$!
  wait $pid
  sleep 30
done
