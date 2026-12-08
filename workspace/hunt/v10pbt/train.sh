#!/bin/bash
# PBT 실행 v10pbt (11-26, v10 이터 1,950 에서 갈라 -- 멤버 4 + 대조군 1): 완전히 새 가중치 (무작위, 증류 초기값 없음).  docs/리그_개편안_1위참고.md 8.4
#   관측 판 9 · 행동 격자 q27 · 몸통 [512, 512] · 환경 65,472 · 보상 판 10 (reward_v10, 도주 시간 감점 포함) -- v9q 와 같다.
#   다른 것: 고정 상대는 싸움을 처음 배우는 몫으로 ace 4 좌석 + 연습1 · 연습2 (v10/rivals) 8 좌석만 (11-26 사용자: "둘 다 싸움을 못 해서 일단 투입"),
#            나머지 고정 상대는 검증으로, 리그 판정 수학 (--league-mix, 현역 16),
#            학습률 3e-4 -> Main 12.4 억 스텝마다 절반 -> 바닥 5e-5, 엔트로피 계수 1e-3 -> 바닥 1e-4, 판 위상 흩뜨리기.
# 죽으면 이어받아 다시 띄운다 (이어받기에서도 판 위상을 다시 흩뜨린다).  멈추기: v10pbt/STOP
PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
export AIRCOMBAT_ACTION_GRID=q27
export AIRCOMBAT_SWAP_P=0.5
export AIRCOMBAT_ENT_TARGET=0.6   # 11-26 밤 PBT 끔: 엔트로피 목표 0.6 (기본 1.0)
export AIRCOMBAT_FOE_NOTE_DELTAS=1
export AIRCOMBAT_TAIL_START_P=0
export AIRCOMBAT_TAIL_CHASED_P=0.67
export AIRCOMBAT_TAIL_DIST_M=1200,3500
R=/c/aircombat-ab/hunt/v10pbt
V=/c/aircombat-ab/hunt/reward_v10
cd /c/aircombat-rl-private/student
n=$(ls $R/train_*.log 2>/dev/null | wc -l)
while [ ! -f $R/STOP ]; do
  n=$((n+1))
  if [ -f $R/v10pbt/last.zip ]; then RUN="--resume v10pbt"; else echo "v10pbt 는 v10 에서 갈라 이어받기만"; exit 1; fi
  echo "== 시작 $n $(date +%m-%d\ %T) $RUN" | tee -a $R/restarts.txt
  PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=$V/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$V/plugin_v10.py AIRCOMBAT_EXP_REWARD_FILE=$V/exploiters.yaml \
  "$PY" -u C:/aircombat-ab/comp/run_capped.py --team M -- --seed 0 $RUN \
    --runs-dir $R --envs 65472 --steps 1000000000000 --v2-net-arch 512,512 --seats 192 --exp-seats 19 \
    --exploiters mirror_a,mirror_b,cautious,aggro,mirror_c --v1-fixed off --v2-fixed off --ace-seats 4 --rivals $R/rivals --rival-seats 8 \
    --league-mix --active-selves 16 --stagger --lr-decay 1.24e9:2e-4 --absorb C:/aircombat-ab/hunt/x512/snaps/x512_it66010.zip:401:1 --absorb-alt off > $R/train_$n.log 2>&1 &
  pid=$!
  tail -n +1 -f --pid=$pid $R/train_$n.log
  wait $pid
  sleep 30
done
