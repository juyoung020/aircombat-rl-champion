#!/bin/bash
# s69 (11-30 사용자 "처음부터 다시 학습해서 해보자"): 판 12 = 관측 판 11 + LayerNorm · SiLU 잔차 512 x 3 + AdamW (weight decay 1e-4) (T5-3), 무작위 가중치에서.
#   s68 과 같은 리그 · 보상 판 10.5 · 착취자 5 · 좌우 대칭 · 보조 특권 칸.  처음부터라 정규화 통계 동결 끔, 학습률 기본 일정, 엔트로피 목표 1.0.  torch 경로 (--no-v2-fused --no-v2-precision).
#   즉시 조치  T1-2 진 판 어드밴티지 x2 없음 (LOSS_ADV_W 1) · T1-3 정규화 통계 동결 (NORM_FREEZE 1)
#   1 단계     T2-3 상대 풀 교체 256 명 / 75 이터 · T2-4 환경 65,472 · 롤아웃 96 · 에폭 2
#   2 단계     T3-1 계열 상한 + (1 - p)^2 · T3-2 좌석 착취자 사본 75 (Main 의 29 %) · 라이벌 146 (57 %, 그중 쉬운 상대 30 %) · 나머지 셀프 · 봇 · ace
#              T3-3 학습하는 착취자 5 명 (Main 에서 출발, 각 23 좌석) · T3-4 쉬운 상대는 은퇴 대신 리플레이 몫
# 죽으면 이어받아 다시 띄운다.  멈추기: s69/STOP
PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
export AIRCOMBAT_ACTION_GRID=q27
export AIRCOMBAT_SWAP_P=0.5
export AIRCOMBAT_FOE_NOTE_DELTAS=1
export AIRCOMBAT_TAIL_START_P=0
export AIRCOMBAT_REST_SEATS=999
export AIRCOMBAT_ENT_TARGET=1.0
export AIRCOMBAT_LOSS_ADV_W=1
export AIRCOMBAT_NORM_FREEZE=0
export AIRCOMBAT_EXP_OPP_EACH=15
export AIRCOMBAT_RIVAL_SUB=44
export AIRCOMBAT_RIVAL_BF16=1
export AIRCOMBAT_RIVAL_ACTIVE=256
export AIRCOMBAT_RIVAL_SWAP_IT=75
export AIRCOMBAT_RIVAL_REPLAY=0.3
export AIRCOMBAT_RIVAL_PFSP=sq
export AIRCOMBAT_SYM_KL=0.01   # T5-1 좌우 대칭 학습
export AIRCOMBAT_AUX_PRIV=1   # T4-4 보조 머리가 특권 14 칸 (상대 실제 명령 · 목표 오차) 도 맞힌다
R=/c/aircombat-ab/hunt/s69
V=/c/aircombat-ab/hunt/reward_v105   # 11-30 사용자: 받은 계획의 보상 판 10.5 를 바로 (전 reward_v10_78k, 이터 1,020 까지)
cd /c/aircombat-rl-private/student
n=$(ls $R/train_*.log 2>/dev/null | wc -l)
while [ ! -f $R/STOP ]; do
  n=$((n+1))
  if [ -f $R/s69/last.zip ]; then SRC="--resume s69"; else SRC="--run s69 --obs-version 12 --scratch"; fi
  echo "== 시작 $n $(date +%m-%d\ %T) $SRC" | tee -a $R/restarts.txt
  PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=$V/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$V/plugin_v10.py AIRCOMBAT_EXP_REWARD_FILE=$V/exploiters.yaml \
  "$PY" -u C:/aircombat-ab/comp/run_capped.py --team M15 -- --seed 0 $SRC \
    --runs-dir $R --envs 65472 --n-steps 96 --steps 1000000000000 --v2-net-arch 512,512,512 --no-v2-fused --no-v2-precision --rivals /c/aircombat-ab/hunt/s65/rivals \
    --seats 372 --exp-seats 23 --rival-seats 146 --exploiters mirror_a,mirror_b,cautious,aggro,mirror_c --n-epochs 2 \
    --log-envs 256 --v1-fixed off --v2-fixed off --bot-seats bt2=3,bt3=3,bt4=3 --ace-seats 1 --perm-every off --stagger \
    --lr-decay 1.24e9:5e-5 > $R/train_$n.log 2>&1 &
  pid=$!
  wait $pid
  sleep 30
done
