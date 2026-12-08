#!/bin/bash
# s68ac 검증 루프 -- train.sh 의 규칙 · 격자 그대로, 출발만 대회 비율 (나란히 2 : 추격 2 : 정면 1, 공식 출발값 50 %) 로 잰다.
#   bash val.sh   (저장소 tools/val_loop.sh 를 이 PC 경로로 바꿔 돌린다 -- 이터 100 마다 $AB/hunt/s68ac/eval.txt, 뷰어 검증 표)
#   멈추기: $AB/hunt/s68ac/STOP_EVAL.  환경 변수는 train.sh 와 같다 (AIRCOMBAT_AB · AIRCOMBAT_REPO · AIRCOMBAT_PY)
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) AB=${AIRCOMBAT_AB_ROOT:-${AIRCOMBAT_AB:-/c/aircombat-ab}}; PY=${AIRCOMBAT_PY:-${PYTHON:-python3}} ;;
  *) AB=${AIRCOMBAT_AB_ROOT:-${AIRCOMBAT_AB:-$HOME/aircombat-ab}}   # 리눅스 (12-03 포팅): ROS 등의 PYTHONPATH 가 섞이면 다른 numpy · torch 가 잡힌다
     unset PYTHONPATH
     PY=${AIRCOMBAT_PY:-${PYTHON:-}}
     for c in "$HOME/miniconda3/envs/aircombat-cu/bin/python" "$HOME/anaconda3/envs/aircombat-cu/bin/python" "$HOME/.venvs/aircombat-cu/bin/python"; do
       [ -z "$PY" ] && [ -x "$c" ] && PY=$c
     done
     PY=${PY:-python3} ;;
esac
REPO=${AIRCOMBAT_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
eval "$(grep -E '^export AIRCOMBAT_' "$REPO/hunt/s68ac/train.sh" | sed 's/   #.*//' | sed "s|\$AB|$AB|g")"
export AIRCOMBAT_MATCH5_P=0.6 AIRCOMBAT_MATCH5_HEADON_P=0.3333 AIRCOMBAT_MATCH5_EXACT_P=0.5 AIRCOMBAT_MATCH5_SIDE_P=0.5
# 12-03 사용자 "검증 표 쫓음만 · 쫓김만으로 -- 다른 건 안 봐도 돼": S68_VAL_SIDE 가 있으면 그 출발만 (0 = 쫓음 · 1 = 쫓김, 추격만 · 매 판 교수님 흔들기)
if [ -n "${S68_VAL_SIDE:-}" ]; then
  export AIRCOMBAT_MATCH5_P=1 AIRCOMBAT_MATCH5_HEADON_P=0 AIRCOMBAT_MATCH5_EXACT_P=0 AIRCOMBAT_MATCH5_SIDE_P=$S68_VAL_SIDE
  export VAL_PAIR_SWAP=0   # 검증 서버가 출발마다 좌석을 맞바꾸지 않게 (gpu/val_kernel.py) -- 안 하면 절반이 반대 역할
fi
# 검증 서버의 판정 커널은 보상 플러그인 판 10 (judge · 상태 (n, 9)) 이 필요하다 -- 보상 값은 검증에 안 쓰이고 판정만
export AIRCOMBAT_REWARD_FILE=$AB/hunt/reward_v105/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$AB/hunt/reward_v105/plugin_v10.py
# tools/val_loop.sh 는 자료 폴더 · 파이썬을 환경 변수로 받는다 (12-03 리눅스 포팅) -- 고쳐 쓰지 않고 그대로 부른다
AIRCOMBAT_AB_ROOT=$AB PYTHON=$PY exec bash "$REPO/tools/val_loop.sh" "${S68AC_RUN:-${S68_RUN:-s68ac}}"   # 정면판이면 train.sh 와 같은 S68_RUN
