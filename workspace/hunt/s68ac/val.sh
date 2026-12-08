#!/bin/bash
# s68ac 검증 루프 -- train.sh 의 규칙 · 격자 그대로, 출발만 대회 비율 (나란히 2 : 추격 2 : 정면 1, 공식 출발값 50 %) 로 잰다.
#   bash val.sh   (저장소 tools/val_loop.sh 를 이 PC 경로로 바꿔 돌린다 -- 이터 100 마다 $AB/hunt/s68ac/eval.txt, 뷰어 검증 표)
#   멈추기: $AB/hunt/s68ac/STOP_EVAL.  환경 변수는 train.sh 와 같다 (AIRCOMBAT_AB · AIRCOMBAT_REPO · AIRCOMBAT_PY)
AB=${AIRCOMBAT_AB:-/c/aircombat-ab}
REPO=${AIRCOMBAT_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
PY=${AIRCOMBAT_PY:-python3}
eval "$(grep -E '^export AIRCOMBAT_' "$REPO/hunt/s68ac/train.sh" | sed 's/   #.*//' | sed "s|\$AB|$AB|g")"
export AIRCOMBAT_MATCH5_P=0.6 AIRCOMBAT_MATCH5_HEADON_P=0.3333 AIRCOMBAT_MATCH5_EXACT_P=0.5 AIRCOMBAT_MATCH5_SIDE_P=0.5
# 검증 서버의 판정 커널은 보상 플러그인 판 10 (judge · 상태 (n, 9)) 이 필요하다 -- 보상 값은 검증에 안 쓰이고 판정만
export AIRCOMBAT_REWARD_FILE=$AB/hunt/reward_v105/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$AB/hunt/reward_v105/plugin_v10.py
exec bash <(sed -e "s|/c/aircombat-ab|$AB|g" -e "s|cd /c/aircombat-rl-private/student|cd \"$REPO/student\"|" \
               -e "s|^P=.*|P=\"$PY\"|" "$REPO/tools/val_loop.sh") s68ac
