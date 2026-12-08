#!/bin/bash
# 통합 크리틱 예측률 시험: $1 = 이름, 나머지 = 환경 변수 (KEY=VAL)
name=$1; shift
T=/c/aircombat-ab/hunt/_smoke/$name; mkdir -p $T; rm -rf $T/g0_* 2>/dev/null
V=/c/aircombat-ab/hunt/reward_v11
cd /c/aircombat-rl-private/student
export AIRCOMBAT_ACTION_GRID=q27 AIRCOMBAT_SWAP_P=0.5 AIRCOMBAT_FOE_NOTE_DELTAS=1 AIRCOMBAT_TAIL_START_P=0 AIRCOMBAT_RIVAL_SUB=22 AIRCOMBAT_RIVAL_BF16=1 AIRCOMBAT_SHARED_BODY=1 AIRCOMBAT_TEACHER_ZIP=C:/aircombat-ab/hunt/s66/s66_init_v10.zip AIRCOMBAT_TEACH_IT=0 AIRCOMBAT_TEACH_R2=-1 AIRCOMBAT_ENT_TARGET=0.65 AIRCOMBAT_GAE_LAMBDA=0.998
for kv in "$@"; do export "$kv"; done
PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=$V/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$V/plugin_v10.py AIRCOMBAT_EXP_REWARD_FILE=$V/exploiters.yaml timeout ${TMO:-150} "/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe" -u gpu/train_gpu.py --seed 0 --runs-dir $T --obs-version 10 --bc /c/aircombat-ab/hunt/s66/s66_init_v10.zip --envs 2816 --seats 16 --n-steps 200 --steps 300000000 --rivals /c/aircombat-ab/hunt/_smoke/rivals --rival-seats 4 --exploiters "" --n-epochs 1 --aux-coef 0 --log-envs 256 --v1-fixed off --v2-fixed off --bot-seats bt2=1 --ace-seats 1 --perm-every off --lr-decay 1:2e-5 > $T/log.txt 2>&1
P=$(ls $T/*/progress.json | head -1)
echo "== $name  tracebacks $(grep -ac '^Traceback' $T/log.txt)  $(grep -a '^[A-Za-z]*Error' $T/log.txt | head -1 | cut -c1-150)"
"/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe" -c "
import json,sys
L=[]
for x in open(sys.argv[1],encoding='utf-8',errors='ignore').read().splitlines()[1:]:
    try: L.append(json.loads(x))
    except: pass
print(len(L),'EV', [round(r.get('train/explained_variance',0),2) for r in L[2::max(1,len(L)//12)]])" "$P"
