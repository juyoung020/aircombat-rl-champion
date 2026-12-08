#!/bin/bash
# s68ab 검증 루프 -- train.sh 의 규칙 · 격자 · 출발 (나란히 · 나란히 바꿈) 그대로, 씨앗 고정.
#   bash val.sh          (tools/val_loop.sh s68ab -- 이터 100 마다 hunt/s68ab/eval.txt, 뷰어 검증 표).  멈추기: hunt/s68ab/STOP_EVAL
eval "$(grep -E '^export AIRCOMBAT_' /c/aircombat-ab/hunt/s68ab/train.sh | sed 's/   #.*//')"
# 12-03 14:5x 사용자 "검증 평가 나란히에 대해서만 찍히게": 출발 = 나란히 · 나란히 바꿈만 (학습과 같은 출발, 공식 출발값 50 %), 씨앗 고정 (VAL_SEED) --
#   이터 2,300 무렵부터 eval.txt 는 나란히 판만이다 (그 전 줄은 대회 출발 비율 · 회차마다 다른 씨앗)
export AIRCOMBAT_MATCH5_P=0 AIRCOMBAT_MATCH5_EXACT_P=0.5 VAL_SEED=90000
# 검증 서버의 판정 커널은 보상 플러그인 판 10 (judge · 상태 (n, 9)) 이 필요하다 -- 보상 값은 검증에 안 쓰이고 판정만 (원래 s68 검증과 같다)
export AIRCOMBAT_REWARD_FILE=/c/aircombat-ab/hunt/reward_v105/reward.yaml AIRCOMBAT_REWARD_PLUGIN=/c/aircombat-ab/hunt/reward_v105/plugin_v10.py
exec bash /c/aircombat-rl-private/tools/val_loop.sh s68ab
