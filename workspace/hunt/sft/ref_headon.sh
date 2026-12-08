#!/bin/bash
# 정면 판만 (12-03 s68ad 정면 모델 판정) -- 기준 경로 (torch, gpu.val_gpu) 넓은 검증 -- 모델 하나씩 (개체 수가 같아야 판별 출발이 같다), 상대 127 (gpu_gauntlet.sh 목록에서 큰 행동 머리 넷 뺌)
#   bash ref_gauntlet.sh <s68|other> <출력 pt> <zip> [GG_GRID]      결과: --dump (raw · starts)
H=/c/aircombat-ab/hunt; PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
FAM=$1; OUT=$2; Z=$3; GRID=${4:-}
eval "$(grep -E '^export AIRCOMBAT_' $H/s68/train.sh | grep -vE 'RIVAL_|MATCH5_|REST_|EXP_|CONT_FIT' | sed 's/   #.*//')"
export AIRCOMBAT_ACTION_GRID="$(cat $H/sft/grid_s68_it24600.txt)"
#   12-03 대표 51 출발별 재측정: 제출본 계열 (분리 머리) 이라도 격자가 다르면 (속도 3 칸 등) 4 번째 인자로 그 격자
[ "$FAM" = s68 ] && [ -n "$GRID" ] && export AIRCOMBAT_ACTION_GRID=$GRID
if [ "$FAM" != s68 ]; then unset AIRCOMBAT_ACTION_FACTOR AIRCOMBAT_OBS_DROP AIRCOMBAT_ENT_TARGET; if [ -n "$GRID" ]; then export AIRCOMBAT_ACTION_GRID=$GRID; else unset AIRCOMBAT_ACTION_GRID; fi; fi
export AIRCOMBAT_TAIL_START_P=0 AIRCOMBAT_SPAWN_SPEED_P=0 AIRCOMBAT_SPAWN_SPEED_P_TAIL=0 AIRCOMBAT_RAND_START_P=0 AIRCOMBAT_START_POS_M=0
export AIRCOMBAT_MATCH5_P=1 AIRCOMBAT_MATCH5_HEADON_P=1 AIRCOMBAT_MATCH5_EXACT_P=0.5 AIRCOMBAT_MATCH5_SIDE_P=0.5   # 정면만 (12-03 사용자 "헤드온 판정부터")
opps=()
for z in /c/aircombat-ab/comp/results/round3.zips/*.zip; do opps+=("$(basename $z .zip)=$(cygpath -m $z)"); done
opps+=("bt2=bt2" "bt3=bt3" "bt4=bt4" "bt5=bt5")
for z in $H/x512/rivals/*.zip; do opps+=("고정_$(basename $z .zip)=$(cygpath -m $z)"); done
opps+=("ext_team=team:C:/aircombat-ab/hunt/ext_models/ext_team")
BIG="rr076_s68_snaps_s68_it22300.zip rr083_keep_s68_it24600_submitted.zip rr091_s68_snaps_s68_it16300.zip rr093_s68_snaps_s68_it10900.zip"
for z in $H/sft/rivals/*.zip; do b=$(basename $z); case $b in t6_*) continue;; esac; [[ " $BIG " == *" $b "* ]] && continue; opps+=("$(basename $z .zip)=$(cygpath -m $z)"); done
cd /c/aircombat-rl-private/student
PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=C:/aircombat-ab/hunt/reward_v105/reward.yaml AIRCOMBAT_REWARD_PLUGIN=C:/aircombat-ab/hunt/reward_v105/plugin_v10.py \
  "$PY" -u -m gpu.val_gpu "$(cygpath -m $Z)" --opp "${opps[@]}" --games 100 --seed 0 --dump "$(cygpath -m $OUT)" > "$OUT.log" 2>&1
echo "$(date +%T) $(basename $OUT) 끝 (상대 ${#opps[@]})"
