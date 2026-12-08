#!/bin/bash
PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
R=/c/aircombat-ab/hunt/dn_test
export AIRCOMBAT_ACTION_GRID="$(cat $R/factor.txt)" AIRCOMBAT_ACTION_FACTOR=1 AIRCOMBAT_ENT_TARGET=1.14
export AIRCOMBAT_SWAP_P=0.5 AIRCOMBAT_FOE_NOTE_DELTAS=1 AIRCOMBAT_TAIL_START_P=0 AIRCOMBAT_REST_SEATS=999
export AIRCOMBAT_LOSS_ADV_W=1 AIRCOMBAT_NORM_FREEZE=1 AIRCOMBAT_EXP_OPP_EACH=1
export AIRCOMBAT_RIVAL_SUB=44 AIRCOMBAT_RIVAL_BF16=1 AIRCOMBAT_RIVAL_ACTIVE=32 AIRCOMBAT_RIVAL_SWAP_IT=75 AIRCOMBAT_RIVAL_REPLAY=0.3 AIRCOMBAT_RIVAL_PFSP=sq
export AIRCOMBAT_SYM_KL=0.01 AIRCOMBAT_AUX_PRIV=1
export AIRCOMBAT_EXP_HEADS="$(cat $R/heads.txt)"
V=/c/aircombat-ab/hunt/reward_v105
cd /c/aircombat-rl-private/student
SRC="--run fx --obs-version 11 --bc $R/main_factor_fit.zip"
[ -f $R/fx/last.zip ] && SRC="--resume fx"
PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=$V/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$V/plugin_v10.py AIRCOMBAT_EXP_REWARD_FILE=$V/exploiters.yaml \
"$PY" -u C:/aircombat-ab/comp/run_capped.py --team M15 -- --seed 0 $SRC \
  --runs-dir $R --envs ${ENVS:-4096} --n-steps 96 --steps ${STEPS:-6000000} --v2-net-arch 512,512 --rivals /c/aircombat-ab/hunt/s65/rivals \
  --seats 64 --exp-seats 2 --rival-seats 16 --exploiters mirror_a,mirror_b,cautious,aggro,mirror_c,h_cont,h_mid15,h_v20,h_x4,h_dense --n-epochs 2 \
  --log-envs 64 --v1-fixed off --v2-fixed off --bot-seats bt2=1,bt3=1,bt4=1 --ace-seats 1 --perm-every off --stagger --lr-decay 1:2e-5 $EXTRA
