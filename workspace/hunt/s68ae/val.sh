#!/bin/bash
# s68ae 검증 -- 쫓김 출발만 (리눅스 S68_VAL_SIDE=1 과 같은 출발: MATCH5_P 1 · HEADON_P 0 · EXACT_P 0 · SIDE_P 1), 씨앗 고정, 판정은 보상 판 10 (검증 서버 판정 커널)
eval "$(grep -E '^export AIRCOMBAT_' /c/aircombat-ab/hunt/s68ab/train.sh | grep -vE 'MATCH5|WIDE_BATCH' | sed 's/   #.*//')"
export AIRCOMBAT_MATCH5_P=1 AIRCOMBAT_MATCH5_HEADON_P=0 AIRCOMBAT_MATCH5_EXACT_P=0 AIRCOMBAT_MATCH5_SIDE_P=1 VAL_SEED=90000
export AIRCOMBAT_REWARD_FILE=/c/aircombat-ab/hunt/reward_v105/reward.yaml AIRCOMBAT_REWARD_PLUGIN=/c/aircombat-ab/hunt/reward_v105/plugin_v10.py
exec bash /c/aircombat-rl-private/tools/val_loop.sh s68ae
