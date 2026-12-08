#!/bin/bash
# s68ab (12-03 사용자 "기존 제출본에서 학습을 더 하자 -- 파인튜닝이 아니라 체크포인트로 이어서 학습, 나란히로만 배우자"):
#   s68 이터 24,600 (12-02 07:44 제출본, hunt/keep/s68_it24600_submitted.zip -- 가중치 + 옵티마이저 상태) 에서 s68 학습 설정 그대로 이어서.
#   s68 과 다른 점 (지금 s68 실행은 그 뒤 관측 판 13 · 속도 3 칸으로 바뀌어 같은 폴더로는 못 잇는다 -- 새 실행 폴더):
#     - 관측 판 11 · 격자 기수 121 x 속도 81 (제출본 그대로, hunt/sft/grid_s68_it24600.txt)
#     - 출발 = 나란히만 (AIRCOMBAT_MATCH5_P=0, 두 좌석 반반, 공식 출발값 50 %)
#     - 봇 자리에 교수님 pursuit 4 · lead 4 더, ace 1 -> 4 (12-03: 제출본 · 나란히 파인튜닝이 바로 쫓아오는 상대에게 나란히에서 도주 -> 도주 실격패)
#     - 착취자 없음 (12-03 사용자 "착취자 다 중지하고 보편성 있는 모델들 다 올려줘").  Main 372 좌석 = 라이벌 330 + 봇 16 + ace 4 + 자가대전 22
#     - 라이벌 = 골라 둔 보편형 107 (hunt/b13r/rivals: 100 개 풀리그 rr100 상위 101 + 팀6 6, 팀6 은 자리 3 배) 전부 동시에
#     - 실행 이터는 0 부터 센다 (= s68 24,600 + 이터)
#   규칙 · 보상 · 학습률은 지금 s68 train.sh 그대로 (교수님 도주 규칙 30 초 매번 패, 보상 reward_v20).
# 죽으면 이어받아 다시 띄운다.  멈추기: s68ab/STOP.  검증 루프는 val.sh (대회 출발 비율로 잰다)
PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
export AIRCOMBAT_ACTION_GRID="$(cat /c/aircombat-ab/hunt/sft/grid_s68_it24600.txt)"   # 제출본 격자 기수 121 x 속도 81
export AIRCOMBAT_ACTION_FACTOR=1   # 기수 · 속도 출력 분리 (머리 121 + 3, 결정론은 각각 argmax)
export AIRCOMBAT_SWAP_P=0.5
export AIRCOMBAT_FOE_NOTE_DELTAS=1
export AIRCOMBAT_TAIL_START_P=0   # 12-02 사용자 "교수님이 정해준 비중으로 다시": 근거리 꼬리 출발 끔 (바둑판 출발 10 % 가 근거리 전방위를 맡는다). 전 0.2
export AIRCOMBAT_TAIL_DIST_M=400,2000   # 뒤 기체 거리 0.4 ~ 2 km (전 1.5 ~ 3 km)
export AIRCOMBAT_TAIL_OFF_DEG=100   # 앞 기체 기수가 시선에서 +-100 도 -- 6 시부터 옆구리까지 (전 +-20 도)
export AIRCOMBAT_TAIL_CHASED_P=0.5   # 반은 우리가 쫓기고 (방어 · 측면 위협) 반은 쫓는다
export AIRCOMBAT_TAIL_FREE_P=0.25   # 12-01 18:33 Neon High 안: 꼬리 출발의 1/4 은 뒤 기체 기수도 무작위 -- 근거리 중립 · 정면 (전체의 5 %)
export AIRCOMBAT_SPAWN_SPEED_P=0   # 12-02: 대회 배치는 교수님 흔들림 (속도 +-10 %) 그대로. 전 0.1
export AIRCOMBAT_SPAWN_SPEED_P_TAIL=0   # 12-02 15시 교수님 출발 그대로 (꼬리 출발 0 이라 원래 안 쓰임)
export AIRCOMBAT_SPAWN_SPEED_KT=364,649   #   바둑판: 빨라도 이득이 없고 (짝 비교 -0.004) 1 km 안에서는 더 진다 -- 속도 차 출발을 학습에 한 번도 못 봤다
export AIRCOMBAT_DAMAGE=aimaspect   # 12-02 교수님 새 대회 규칙 (12-01 밤 공지 · templates/project_wvr arena.aim_aspect_rate): 기총 피해 = 1.0 x (1 - 조준오차/30) x (0.15 + 0.85 max(0, cos aa)), 거리 무관 -- 전 고정 0.33/s
export AIRCOMBAT_RAND_DIST_M=400,5000   # 12-02 바둑판 (극좌표 + 속도 띠, 12-01 #18 ~ #23) 과 같은 거리 0.4 ~ 5 km
export AIRCOMBAT_MATCH5_P=0   # 12-03 사용자 "나란히로만 배우자": 출발 = 나란히만 (두 좌석 반반)
export AIRCOMBAT_MATCH5_HEADON_P=0.3333
export AIRCOMBAT_MATCH5_EXACT_P=0.5   # 12-02 15시 사용자 "오버피팅": 공식 대진 출발 그대로 (match.py 기본 seed0, 모든 대진 같은 흔들림) 50 %, 나머지는 교수님 config 흔들기 (기수 +-10 도 · 속도 +-10 %)
export AIRCOMBAT_START_POS_M=0   # 12-02 15시 사용자 "위치 흔들기 빼, 교수님이랑 똑같은 거로 다 통일 (검증 · 학습), 오버피팅" (교수님 config position_m 0)
export AIRCOMBAT_RAND_START_P=0   # 12-02 15시 사용자 "교수님이랑 똑같은 거로 통일": 바둑판 뺌
export AIRCOMBAT_FLEE_LOSS=1   # 12-02 교수님 도주 규칙 (3 km 넘음 · 벌어짐 · 상대가 3-9 선 뒤 · 상대가 겨눔, 30 초) -- 학습자 도주는 매번 그 순간 패
export AIRCOMBAT_FLEE_TIME_S=30   # 12-02 15시 사용자 "교수님이랑 똑같은 거로 통일": 우리 도주도 교수님 30 초
export AIRCOMBAT_FOE_FLEE_WIN=1   # 12-02 사용자 "실격승 이용": 상대 도주 30 초 = 그 순간 학습자 승 (교수님 규칙, 학습은 첫 도주 봐주기 없이 매번)
export AIRCOMBAT_REST_SEATS=2
export AIRCOMBAT_REST_TO_RIVAL=1   # 12-02 사용자 "쉬는 동안 GPU 는 Main 에": 쉬는 착취자가 내놓은 좌석 -> 라이벌 (자가대전 아님)
export AIRCOMBAT_REST_TO=exploit   # 12-02 사용자 "쉬는 착취자 좌석 낭비 해결": 내놓은 좌석 -> 착취자 본체 좌석
export AIRCOMBAT_MAIN_REST_EPOCHS=1   # 12-02 사용자 "쉬고 있을 때 Main 이 학습 더 하게": 쉬는 착취자 4 명 이상이면 Main 에폭 +1
export AIRCOMBAT_SELF_PFSP_ONLY=1   # 12-02 사용자 "자가대전 1 석은 셀프플레이": 자가대전 후보 = Main 자기 스냅샷만 (착취자 사본 뺌)
export AIRCOMBAT_EXP_REST_OPP_W=3   # 12-02 사용자 "쉬는 착취자 비중 높여": 쉬는 착취자 사본이 Main 상대 좌석 3 배 (합 그대로)
#                                                                                                                                                          
export AIRCOMBAT_ENT_TARGET=1.2   # 분리 머리 121 x 81 (s68 24,600 당시 값)
export AIRCOMBAT_LOSS_ADV_W=1
export AIRCOMBAT_NORM_FREEZE=1
export AIRCOMBAT_WIDE_BATCH=65536   # 12-03 17:2x 사용자 "미니배치 올려봐 -- 고고": 넓은 머리 상한 32,768 (1,089 칸 시절 메모리) 을 기본 65,536 으로 -- 지금 머리는 121 + 81 칸이라 메모리 여유
export AIRCOMBAT_EXP_OPP_EACH=20
export AIRCOMBAT_ACE_ALT_HOLD=1   # 12-01 사용자: ace 도 학습자처럼 고도 2 만 ft 고정 (원본은 상대 고도 x2 를 따라가 고도 띠 밖 실격 -- ace 판 94.5 % 가 실격승)
export AIRCOMBAT_OBS_DROP=C:/aircombat-ab/hunt/s68/obs_drop_time.json   # 12-01 사용자 "시간 필요 없다": 남은 시간 칸 (51) 을 정책망에서 가림, 가치망은 본다
#   같은 날 규칙 봇 bt · bt2 · bt3 · bt4 의 이탈 (교차 뒤 650 kt 로 곧게 도망) 을 다시 붙기로 (my_bt*.py RE_GAIN · gpu/script_bots.py) -- 봇 자리도 이 재시작부터
export AIRCOMBAT_CONT_FIT_OBS=C:/aircombat-ab/hunt/dn_test/obs_main.pt   # 12-01 연속 착취자 평균 머리를 Main 기대 행동에 맞춘 출발 (gpu/exp_heads.cont_fit)
export AIRCOMBAT_RIVAL_SUB=4   # 칸 하나 4 판 -> 좌석당 44 칸 (12-01: 44 판이면 좌석당 4 칸이라 라이벌 자리 ~600 뿐, 절반 줄이기 1,820 명 중 2/3 가 못 앉았다)
export AIRCOMBAT_RIVAL_BF16=1
export AIRCOMBAT_RIVAL_ACTIVE=$(ls /c/aircombat-ab/hunt/b13r/rivals/*.zip | wc -l)   # 골라 둔 107 전부 동시에
export AIRCOMBAT_RIVAL_SWAP_IT=75
export AIRCOMBAT_RIVAL_REPLAY=0.3
export AIRCOMBAT_RIVAL_PFSP=sq
export AIRCOMBAT_RIVAL_HEAVY='t6_team'   # 팀6 자리 3 배
export AIRCOMBAT_SYM_KL=0.01   # T5-1 좌우 대칭 학습
export AIRCOMBAT_AUX_PRIV=1   # T4-4 보조 머리가 특권 14 칸 (상대 실제 명령 · 목표 오차) 도 맞힌다
export AIRCOMBAT_EXP_HEADS='h_dense=h=-30,-29.5,-29,-28.5,-28,-27.5,-27,-26.5,-26,-25.5,-25,-24.5,-24,-23.5,-23,-22.5,-22,-21.5,-21,-20.5,-20,-19.5,-19,-18.5,-18,-17.5,-17,-16.5,-16,-15.5,-15,-14.5,-14,-13.5,-13,-12.5,-12,-11.5,-11,-10.5,-10,-9.5,-9,-8.5,-8,-7.5,-7,-6.5,-6,-5.5,-5,-4.5,-4,-3.5,-3,-2.5,-2,-1.5,-1,-0.5,0,0.5,1,1.5,2,2.5,3,3.5,4,4.5,5,5.5,6,6.5,7,7.5,8,8.5,9,9.5,10,10.5,11,11.5,12,12.5,13,13.5,14,14.5,15,15.5,16,16.5,17,17.5,18,18.5,19,19.5,20,20.5,21,21.5,22,22.5,23,23.5,24,24.5,25,25.5,26,26.5,27,27.5,28,28.5,29,29.5,30;v=-20,-15,-10,-5,0,5,10,15,20|h_cont=cont|c_press=cont'   # 출력층 착취자 다섯 (이름=격자 | cont)
# 12-02 사용자: 학습률 바닥 2e-5 -> 5e-5 (새 대회 규칙에 빨리 맞추게, FP8 감시가 업데이트가 너무 작다고 5,020 이터째 경고)
R=/c/aircombat-ab/hunt/s68ab
V=/c/aircombat-ab/hunt/reward_v20   # 12-02 사용자 "우리 리워드 다 떼고 승패무 + 타격 · 피격 (피격 = 타격의 1/10), 범용성 있게" (전 reward_v105: 잠재 함수 · 사거리 가점 · 6 시 · 정면 · 도주 감점 · 바닥 여유)
cd /c/aircombat-rl-private/student
n=$(ls $R/train_*.log 2>/dev/null | wc -l)
while [ ! -f $R/STOP ]; do
  n=$((n+1))
  if [ -f $R/s68ab/last.zip ]; then SRC="--resume s68ab"; else SRC="--run s68ab --obs-version 11 --bc C:/aircombat-ab/hunt/keep/s68_it24600_submitted.zip"; fi
  echo "== 시작 $n $(date +%m-%d\ %T) $SRC" | tee -a $R/restarts.txt
  PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=$V/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$V/plugin_v20.py AIRCOMBAT_EXP_REWARD_FILE=$V/exploiters.yaml \
  "$PY" -u C:/aircombat-ab/comp/run_capped.py --team M15 -- --seed 0 $SRC \
    --runs-dir $R --envs 130944 --n-steps 30 --steps 1000000000000 --v2-net-arch 512,512 --rivals /c/aircombat-ab/hunt/b13r/rivals \
    --seats 372 --rival-seats 330 --exploiters "" --n-epochs 2 \
    --log-envs 256 --v1-fixed off --v2-fixed off --bot-seats bt3=2,bt4=2,bt5=4,pursuit=4,lead=4 --ace-seats 4 --perm-every off --stagger --no-league-mix \
    --lr-decay 1:0.0001 > $R/train_$n.log 2>&1 &
  pid=$!
  wait $pid
  sleep 30
done
