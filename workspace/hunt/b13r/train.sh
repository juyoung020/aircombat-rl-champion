#!/bin/bash
# b13r (12-02 밤 사용자 "B 번 -- 몸통 하나 + 출발마다 머리, 출발마다 그 출발 1 등을 킥스타팅, 지금 모델은 구리니 새로"):
#   12-02 밤 사용자 "MLP 두 겹 쌓을 이유 없다, 밀고 다시" -> 몸통 **한 겹 2048** (옛 512 x 2 실행은 _old_512x2_1202/ 로)
#   12-03 02:20 GPU 메모리 부족 (22:48 ~ 재시작 반복, 이터 575 -> 686) -> 사용자 "OOM 만 풀기": 환경 89,280 -> 74,400 (자리 372 x 200)
#   정책 = 판 13 관측 (판 11 + 출발 7 칸), 몸통 한 겹 2048 하나 + 행동 · 가치 머리 4 개 (나란히 · 추격 쫓음 · 추격 쫓김 · 정면, my_network.RoutedLinear).
#          출발 칸 7 개는 몸통 입력에서 가리고 머리 고르기에만 (사용자 "나란히 둘로 나눌 필요 없고 바둑판도 필요 없다" -- 나란히 서 · 동 · 그 외 = 한 갈래).
#   시작 = 새 가중치 (tools_v11/fresh_routed.py -- 정규화 통계만 s68 이터 6,100 판 13 에서, NORM_FREEZE 라)
#   킥스타팅 (흡수 route:) = 출발마다 풀리그 (상위 100 + 제출본) 그 출발 1 등 (판 9 선생은 흡수가 못 받아 나란히는 판 8 2 등):
#          나란히 past_k66_it95900 (78 %) | 쫓음 e2 (95 %) | 쫓김 k66_it91900 (61 %) | 정면 e2 (81 %).  lambda 1 -> 0, 2,000 이터
#   상대 = 풀리그 101 개 (판 10 빼고) + 팀6 6 개 (rivals/), 봇 bt3 · bt4 · bt5, 셀프 1 석, 착취자 넷 (12-02 사용자 "착취자 4 개만, 좋은 거" -- 스타일 착취자 각 21 석).  규칙 = 교수님 대회 그대로 (s68 과 같은 출발 · 도주 · 피해)
#   격자 q27 (= 교수님 9 칸을 품는 27 칸 -- k66 · e2 선생 행동을 손실 없이)
# 죽으면 이어받아 다시 띄운다.  멈추기: b13r/STOP
PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
export AIRCOMBAT_ACTION_GRID=q27
export AIRCOMBAT_ROUTE_HEADS=4
export AIRCOMBAT_SWAP_P=0.5
export AIRCOMBAT_FOE_NOTE_DELTAS=1
export AIRCOMBAT_TAIL_START_P=0
export AIRCOMBAT_SPAWN_SPEED_P=0
export AIRCOMBAT_SPAWN_SPEED_P_TAIL=0
export AIRCOMBAT_DAMAGE=aimaspect
export AIRCOMBAT_MATCH5_P=0.6
export AIRCOMBAT_MATCH5_HEADON_P=0.3333
export AIRCOMBAT_MATCH5_EXACT_P=0.5
export AIRCOMBAT_START_POS_M=0
export AIRCOMBAT_RAND_START_P=0
export AIRCOMBAT_FLEE_LOSS=1
export AIRCOMBAT_FLEE_TIME_S=30
export AIRCOMBAT_FOE_FLEE_WIN=1
export AIRCOMBAT_SELF_PFSP_ONLY=1
export AIRCOMBAT_EXP_OPP_EACH=10   # 12-02 사용자 "착취자 한 4 개만, 좋은 거": 스타일 착취자 넷 (mirror_a · cautious · aggro · mirror_c, 출력층 착취자는 출발별 머리와 구조가 달라 뺌) -- Main 쪽 사본 10 석씩
export AIRCOMBAT_ENT_TARGET=0.6   # 27 칸 (s68 27 칸 시절 값)
export AIRCOMBAT_LOSS_ADV_W=1
export AIRCOMBAT_NORM_FREEZE=1
export AIRCOMBAT_ACE_ALT_HOLD=1
export AIRCOMBAT_OBS_DROP=C:/aircombat-ab/hunt/s68/obs_drop_time.json   # 남은 시간 칸 가림 (12-01 사용자 "시간 필요 없다")
export AIRCOMBAT_RIVAL_SUB=4
export AIRCOMBAT_RIVAL_BF16=1
export AIRCOMBAT_RIVAL_ACTIVE=107   # 라이벌 107 개 전부 앉힌다 (s68 의 1 을 그대로 가져와 한 개만 앉던 것, 12-02)
export AIRCOMBAT_RIVAL_SWAP_IT=75
export AIRCOMBAT_RIVAL_REPLAY=0.3
export AIRCOMBAT_RIVAL_PFSP=sq
export AIRCOMBAT_RIVAL_HEAVY='t6_team'   # 팀6 자리 3 배 (live.json 과 같게, 12-02 -- 검증 상대 = 다른 팀 실제 모델)
export AIRCOMBAT_SYM_KL=0.01
export AIRCOMBAT_AUX_PRIV=1
R=/c/aircombat-ab/hunt/b13r
V=/c/aircombat-ab/hunt/reward_v20   # s68 과 같은 보상 (승패무 + 타격 · 피격)
T=C:/aircombat-ab/hunt
ABS="route:$T/s65/rivals/past_k66_it95900.zip|C:/aircombat-ab/e2/last_keep.zip|$T/k66/snaps/k66_it91900.zip|C:/aircombat-ab/e2/last_keep.zip:2000:1"
cd /c/aircombat-rl-private/student
n=$(ls $R/train_*.log 2>/dev/null | wc -l)
while [ ! -f $R/STOP ]; do
  n=$((n+1))
  if [ -f $R/b13r/last.zip ]; then SRC="--resume b13r"; else SRC="--run b13r --obs-version 13 --bc C:/aircombat-ab/hunt/b13r/init/fresh_2048_routed.zip"; fi
  echo "== 시작 $n $(date +%m-%d\ %T) $SRC" | tee -a $R/restarts.txt
  PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=$V/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$V/plugin_v20.py AIRCOMBAT_EXP_REWARD_FILE=$V/exploiters.yaml \
  "$PY" -u C:/aircombat-ab/comp/run_capped.py --team M15 -- --seed 0 $SRC \
    --runs-dir $R --envs 74400 --n-steps 30 --steps 1000000000000 --v2-net-arch 2048 --rivals $R/rivals \
    --seats 372 --exploiters mirror_a,cautious,aggro,mirror_c --exp-seats 21 --rival-seats 238 --n-epochs 2 \
    --log-envs 256 --v1-fixed off --v2-fixed off --bot-seats bt3=2,bt4=2,bt5=4 --ace-seats 1 --perm-every off --stagger --no-league-mix \
    --absorb "$ABS" --absorb-alt off \
    --lr-decay 1:0.0001 > $R/train_$n.log 2>&1 &
  pid=$!
  wait $pid
  sleep 30
done
