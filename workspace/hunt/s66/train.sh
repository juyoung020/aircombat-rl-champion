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
export AIRCOMBAT_RIVAL_SUB=5   # 11-29 s66: 환경 9,300 (좌석 372 x 25, 칸 5 판 x 5 -- 라이벌 1,815 다 앉음) x 판당 400 스텝 = 20 초 (사용자: 판당 스텝 훨씬 더, 20 Hz 초 단위)
export AIRCOMBAT_SHARED_BODY=1   # 11-29 사용자: 메인에 통합 -- 선생 (분리 크리틱) 이 600 이터 동안 어드밴티지 · 가치 목표를 내고, 머리는 롤아웃 전체로 BC
export AIRCOMBAT_CRITIC_MIMIC=0   # 11-29: 통합 + 크리틱 전용 신경망이라 따라하기 칸은 끔 (작은 시험과 같은 설정)
export AIRCOMBAT_SHARED_VGRAD=1e-6:0:0:1e-6   # 11-29 사용자: 크리틱 기울기 끊기 (분리 구조와 같은 효과, 0 은 머리 기울기 나누기라 못 쓴다) -- 전 0.1
export AIRCOMBAT_SIDE_CRITIC=1   # 11-29: 크리틱 전용 신경망 (판세 칸 · 상대 명령 x 4 프레임 · 특권) -- 작은 시험 예측률 0.93
export AIRCOMBAT_SIDE_COLS=all   # 11-29 사용자: 관측 그대로 전부 (390 칸)
export AIRCOMBAT_SIDE_HID=256
export AIRCOMBAT_VHEAD_LS=1   # 11-29: 가치 머리를 롤아웃마다 최소제곱으로 다시 푼다
export AIRCOMBAT_TEACHER_ZIP=C:/aircombat-ab/hunt/s66/s66_init_v10.zip   # 11-29: 선생 = 분리 크리틱 (통합 뒤 zip 엔 없다) -- 처음 한 번 읽고 s66/teacher_critic.pt 로 남긴다
export AIRCOMBAT_TEACH_R2=-1   # 11-29 사용자: 선생 빼자 -- 통합 크리틱이 처음부터 실제 결과 (λ-return) 로 배우고 어드밴티지를 낸다
export AIRCOMBAT_TEACH_IT=0
export AIRCOMBAT_LOSS_ADV_W=2   # 11-29 사용자: 진 판 더 세게 -- 돌려받을 값 < 0 스텝 어드밴티지 x2
export AIRCOMBAT_ENT_TARGET=0.65   # 11-29: s65 가 실제 있던 엔트로피 (H 0.63 ~ 0.66) -- 목표 1.0 이면 계수가 0.05 천장에 붙어 정책이 흐트러진다 (s66_ent1 승 80 -> 70 %)
export AIRCOMBAT_HIST_LR_X=10   # 11-29 사용자: 과거 프레임 칸 (첫 층 0 ~ 282) 학습률 x10
export AIRCOMBAT_GAE_LAMBDA=0.998   # 11-29 사용자: 신용 창 약 20 초 (gamma 0.9995 x 0.998) -- 판당 400 스텝과 맞춤
export AIRCOMBAT_VF_LAMBDA=0.99   # 11-29 사용자: 크리틱 목표만 λ 0.99 (정책 어드밴티지는 0.998) -- 작은 시험 예측률 0.94
export AIRCOMBAT_RIVAL_BF16=1   # 11-29: 라이벌 묶음 bf16
R=/c/aircombat-ab/hunt/s66
V=/c/aircombat-ab/hunt/reward_v11   # 11-29 판 11: 승 +1 · 시간초과 판정승 0 · 무 · 패 -1 (도주 방지는 시간초과 판정승 감점)
cd /c/aircombat-rl-private/student
n=$(ls $R/train_*.log 2>/dev/null | wc -l)
while [ ! -f $R/STOP ]; do
  n=$((n+1))
  if [ -f $R/s66/last.zip ]; then SRC="--resume s66"; else SRC="--run s66 --obs-version 10 --bc $R/s66_it575.zip"; fi
  echo "== 시작 $n $(date +%m-%d\ %T) $SRC" | tee -a $R/restarts.txt
  PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=$V/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$V/plugin_v10.py AIRCOMBAT_EXP_REWARD_FILE=$V/exploiters.yaml \
  "$PY" -u C:/aircombat-ab/comp/run_capped.py --team M15 -- --seed 0 $SRC \
    --runs-dir $R --envs 9300 --n-steps 400 --steps 1000000000000 --v2-net-arch 512,512 --rivals /c/aircombat-ab/hunt/s65/rivals --seats 372 --exp-seats 0 --rival-seats 361 \
    --exploiters "" --n-epochs 1 --aux-coef 0 --log-envs 256 --v1-fixed off --v2-fixed off --bot-seats bt2=3,bt3=3,bt4=3 --ace-seats 1 --perm-every off --lr-decay 1:5e-5 > $R/train_$n.log 2>&1 &
  pid=$!
  tail -n +1 -f --pid=$pid $R/train_$n.log
  wait $pid
  sleep 30
done
