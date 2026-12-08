#!/bin/bash
# s65 (11-28 사용자: "제출본에서 탑50 모델로 다시 학습 -- 걔는 착취자 정도만 만났다"): v10pbt 이터 65,000 (보편성 측정 1 위 · 제출본) 에서 이어 학습.
#   v10pbt 와 같은 관측 판 9 · 행동 격자 q27 · MLP [512, 512] · 환경 65,472 · 보상 reward_v10.  PBT · 흡수 없이 Main 하나.
#   라이벌 = 보편성 측정 (gnt2) 순위에서 도주 벌점 15 이상과 자기 자신을 뺀 위 49 개 (rivals_pick.json)
#            + 교수님 연습1 · 연습2 + (11-28 밤) 검증 상대 전부: 팀6 t6_* · 옛 계보 cv_* · 옛 착취자 oe_* · 제출본이 진 lost_* , 봇 bt2 · bt3 · bt4.  좌석 372 (65,472 의 약수) · 라이벌 204.
#   출발은 교수님 스폰 그대로 (꼬리 배치 끔).
# 죽으면 이어받아 다시 띄운다.  멈추기: s65/STOP
#   11-29 사용자: 착취자는 학습으로 찾지 말고 지금 것 고정 (rivals/xe_*), 상대 = 전 모델 + 셀프 1 석, PPO 에폭 2 -> 1, 라이벌 관측은 판마다 하나.
PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
export AIRCOMBAT_ACTION_GRID=q27
export AIRCOMBAT_SWAP_P=0.5
export AIRCOMBAT_FOE_NOTE_DELTAS=1
export AIRCOMBAT_TAIL_START_P=0
export AIRCOMBAT_TAIL_CHASED_P=0.67
export AIRCOMBAT_TAIL_DIST_M=1200,3500
export AIRCOMBAT_EXP_OPP_EACH=8
export AIRCOMBAT_REST_SEATS=999
export AIRCOMBAT_RIVAL_SUB=110   # 11-29: 환경 327,360 (좌석 372 x 880) -- 칸 110 판 x 8 = 2,888 칸 (392,832 x 20 스텝은 14.5 GB 넘침)
export AIRCOMBAT_RIVAL_BF16=1   # 11-29: 라이벌 묶음 bf16
export AIRCOMBAT_SHARED_BODY=0   # 11-29: 크리틱 BC (VHEAD_FIT) 로 R^2 0.95 넘으면 1 로 (vhead_fit.pt 머리를 붙여 시작)
export AIRCOMBAT_VHEAD_FIT=1   # 11-29 사용자: 공유 전 크리틱 BC -- 정책 몸통 특징 -> 지금 크리틱 예측 선형 머리를 이터마다 맞춤
R=/c/aircombat-ab/hunt/s65
V=/c/aircombat-ab/hunt/reward_v11   # 11-29 판 11: 승 +1 · 시간초과 판정승 0 · 무 · 패 -1 (도주 방지는 시간초과 판정승 감점)
cd /c/aircombat-rl-private/student
n=$(ls $R/train_*.log 2>/dev/null | wc -l)
while [ ! -f $R/STOP ]; do
  n=$((n+1))
  echo "== 시작 $n $(date +%m-%d\ %T) --resume s65" | tee -a $R/restarts.txt
  PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=$V/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$V/plugin_v10.py AIRCOMBAT_EXP_REWARD_FILE=$V/exploiters.yaml \
  "$PY" -u C:/aircombat-ab/comp/run_capped.py --team M15 -- --seed 0 --resume s65 \
    --runs-dir $R --envs 327360 --n-steps 20 --steps 1000000000000 --v2-net-arch 512,512 --rivals $R/rivals --seats 372 --exp-seats 0 --rival-seats 361 \
    --exploiters "" --n-epochs 1 --aux-coef 0 --log-envs 256 --v1-fixed off --v2-fixed off --bot-seats bt2=3,bt3=3,bt4=3 --ace-seats 1 --perm-every off --lr-decay 1.24e9:2e-5 > $R/train_$n.log 2>&1 &
  pid=$!
  tail -n +1 -f --pid=$pid $R/train_$n.log
  wait $pid
  sleep 30
done
