#!/bin/bash
PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
R=/c/aircombat-ab/hunt/zw_test
export AIRCOMBAT_ACTION_GRID='h=-30,-29.5,-29,-28.5,-28,-27.5,-27,-26.5,-26,-25.5,-25,-24.5,-24,-23.5,-23,-22.5,-22,-21.5,-21,-20.5,-20,-19.5,-19,-18.5,-18,-17.5,-17,-16.5,-16,-15.5,-15,-14.5,-14,-13.5,-13,-12.5,-12,-11.5,-11,-10.5,-10,-9.5,-9,-8.5,-8,-7.5,-7,-6.5,-6,-5.5,-5,-4.5,-4,-3.5,-3,-2.5,-2,-1.5,-1,-0.5,0,0.5,1,1.5,2,2.5,3,3.5,4,4.5,5,5.5,6,6.5,7,7.5,8,8.5,9,9.5,10,10.5,11,11.5,12,12.5,13,13.5,14,14.5,15,15.5,16,16.5,17,17.5,18,18.5,19,19.5,20,20.5,21,21.5,22,22.5,23,23.5,24,24.5,25,25.5,26,26.5,27,27.5,28,28.5,29,29.5,30;v=-20,-19.5,-19,-18.5,-18,-17.5,-17,-16.5,-16,-15.5,-15,-14.5,-14,-13.5,-13,-12.5,-12,-11.5,-11,-10.5,-10,-9.5,-9,-8.5,-8,-7.5,-7,-6.5,-6,-5.5,-5,-4.5,-4,-3.5,-3,-2.5,-2,-1.5,-1,-0.5,0,0.5,1,1.5,2,2.5,3,3.5,4,4.5,5,5.5,6,6.5,7,7.5,8,8.5,9,9.5,10,10.5,11,11.5,12,12.5,13,13.5,14,14.5,15,15.5,16,16.5,17,17.5,18,18.5,19,19.5,20' AIRCOMBAT_ACTION_FACTOR=1 AIRCOMBAT_ENT_TARGET=1.14
export AIRCOMBAT_SWAP_P=0.5 AIRCOMBAT_FOE_NOTE_DELTAS=1 AIRCOMBAT_TAIL_START_P=0 AIRCOMBAT_LOSS_ADV_W=1 AIRCOMBAT_NORM_FREEZE=1
export AIRCOMBAT_RIVAL_SUB=44 AIRCOMBAT_RIVAL_BF16=1 AIRCOMBAT_RIVAL_ACTIVE=30 AIRCOMBAT_RIVAL_SWAP_IT=75 AIRCOMBAT_RIVAL_REPLAY=0 AIRCOMBAT_RIVAL_PFSP=sq
export AIRCOMBAT_SYM_KL=0.01 AIRCOMBAT_AUX_PRIV=1
V=/c/aircombat-ab/hunt/reward_v105
cd /c/aircombat-rl-private/student
PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=$V/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$V/plugin_v10.py "$PY" -u C:/aircombat-ab/comp/run_capped.py --team M15 -- --seed 0 --run zw --obs-version 11 --bc $R/main.zip   --runs-dir $R --envs 5632 --n-steps 96 --steps ${STEPS:-70000000} --v2-net-arch 512,512 --rivals $R/rivals   --seats 64 --rival-seats 60 --exploiters "" --n-epochs 2 --log-envs 5632 --v1-fixed off --v2-fixed off --ace-seats 1 --perm-every off --lr-decay 1:2e-5
