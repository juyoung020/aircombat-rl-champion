#!/bin/bash
# s68 (11-30 계획 전부 한꺼번에, 사용자 "다하랬잖아"): s67 이터 약 1,100 (리그 + 보상 판 10.5) 을 관측 판 11 로 옮겨 (tools_v11/to_v11.py, 변환 차 0) 새 실행.
#   s67 에 더해: 관측 판 11 (T4-2 경계 · T4-3 고도 · T5-2 상대 명령 1 · 4 · 10 초 전), 좌우 대칭 학습 (T5-1, SYM_KL 0.01), 보조 머리 특권 14 칸 (T4-4)
#   즉시 조치  T1-2 진 판 어드밴티지 x2 없음 (LOSS_ADV_W 1) · T1-3 정규화 통계 동결 (NORM_FREEZE 1)
#   1 단계     T2-3 상대 풀 교체 256 명 / 75 이터 · T2-4 환경 65,472 · 롤아웃 96 · 에폭 2
#   2 단계     T3-1 계열 상한 + (1 - p)^2 · T3-2 좌석 착취자 사본 75 (Main 의 29 %) · 라이벌 146 (57 %, 그중 쉬운 상대 30 %) · 나머지 셀프 · 봇 · ace
#              T3-3 학습하는 착취자 5 명 (Main 에서 출발, 각 23 좌석) · T3-4 쉬운 상대는 은퇴 대신 리플레이 몫
#   11-30 밤 (이터 약 9,400~) 착취자 10: 기존 5 + 출력층 착취자 5 (h_cont 연속조종 · h_mid15 중간각추가 · h_v20 속도양끝 · h_x4 네칸극단 · h_dense 촘촘균등,
#              보상은 Main 과 같고 행동 머리만 다르다 -- student/gpu/exp_heads.py).  좌석 372 = Main 142 + 착취자 230 (23 x 10),
#              Main 쪽 착취자 사본 4 x 10 = 40 (29 %) · 라이벌 81 (57 %)
#   11-30 밤 (이터 10,6xx~) 사용자 "촘촘균등으로 메인 모델도 출력층 변경": Main · 기존 착취자 5 의 행동 머리를 27 칸 -> 1,089 칸
#              (기수 0.5 도 x 속도 5 kt, tools_v11/regrid.py 보간 -- 결정론 행동 그대로), Main 엔트로피 목표 0.6 (27 칸) -> 0.94 (같은 규칙).
#              머리 폭이 융합 커널을 넘어 Main · 1,089 칸 착취자는 torch 경로.  옛 체크포인트 s68/pre_dense_1130/
#   12-01 새벽 (이터 12,250~) 사용자 "기수 · 속도 출력 분리, 속도도 촘촘하게, 각각 argmax": Main · 기존 착취자 5 를 분리 머리로
#              (tools_v11/regrid.py --fit 실제 관측 17 만 행, 주변 분포 + 결합 argmax 맞추기 -- 바꾼 직후 검증 평균 95 -> 73 %, 사용자가 감수하고 진행).
#              옛 1,089 칸 상태 hunt/backups/s68_pre_factor_1201/
#   12-01 아침 사용자 "촘촘균등 말고 출력층 착취자는 다 약하다, 착취자 6 개 + 메인 1 개": 착취자 = 기존 5 + 촘촘균등 (h_dense).
#              좌석 372 = Main 234 + 착취자 23 x 6, Main 쪽 착취자 사본 11 x 6 = 66 (29 %) · 라이벌 133 (57 %)
#   12-01 아침 버그 고침: 판 위상 흩뜨리기 예열 (무작위 Main) 판이 재시작마다 리그 창에 들어가던 것 (train_gpu._stagger -> discard_acc),
#              기존 쓰레기 줄 정리 (라이벌 22 만 판 등, 백업 hunt/backups/s68_league_before_purge_1201.json), 절반 줄이기 처음부터
#   12-01 아침 사용자 "착취자에 도주형이 있으면 안 된다": mirror_b (도주형) 뺌 -> 착취자 5 (압박돌격 · 정면저격 · 선회전 · 고도슬라이드 · 촘촘균등),
#              좌석 372 = Main 257 + 착취자 23 x 5, Main 쪽 착취자 사본 15 x 5 = 75 · 라이벌 146
#   12-01 사용자 "1,800 개 다 쓰지 말고 무리 1등만" + "완전히 도망형은 제거": 라이벌 폴더 = hunt/rivals_leaders_1201 (가중치 코사인 98 % 무리 1등 + 고정, 도망형 10 뺌 -> 227)
#   착취자 사본은 live.json exp_to_rival 로 라이벌 풀에 계속 추가 (rival_xs_*)
#   12-01 사용자 "착취자 몇 명은 찐 컨티뉴어스로": h_cont (Main 보상 + 연속) · c_press (압박돌격 보상 + 연속) 추가 -> 착취자 7,
#              좌석 372 = Main 225 + 착취자 21 x 7, Main 쪽 착취자 사본 11 x 7 = 77
#   12-01 저녁 (이터 19,4xx~) 사용자 "어디서든 이기는 만능 -- 바둑판 약점 고치기": 근거리 전방위 꼬리 출발 15 % (0.4 ~ 2 km, +-100 도) ·
#              출발 속도 무작위 20 % (364 ~ 649 kt, 두 기체 따로) · 보상 플러그인 바닥 예측 19,150 -> 19,300 ft.
#              되돌림 hunt/backups/s68_train_before_spawn_1201.sh · reward_v105_plugin_before_floor_1201.py, 근거 docs/속도_약점_1201.md
#   12-01 18:33 (이터 19,920~) Neon High 속도 분석 검토 통과분: 꼬리 출발 20 % (그중 1/4 자유 배치 = 근거리 중립 · 정면), 속도 무작위 근거리 60 % · 대회 출발 10 %.
#              되돌림 hunt/backups/s68_train_before_tailspeed_1201.sh, 근거 docs/속도_약점_NeonHigh_1201.md
# 죽으면 이어받아 다시 띄운다.  멈추기: s68/STOP
PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
export AIRCOMBAT_ACTION_GRID='h=-30,-29.5,-29,-28.5,-28,-27.5,-27,-26.5,-26,-25.5,-25,-24.5,-24,-23.5,-23,-22.5,-22,-21.5,-21,-20.5,-20,-19.5,-19,-18.5,-18,-17.5,-17,-16.5,-16,-15.5,-15,-14.5,-14,-13.5,-13,-12.5,-12,-11.5,-11,-10.5,-10,-9.5,-9,-8.5,-8,-7.5,-7,-6.5,-6,-5.5,-5,-4.5,-4,-3.5,-3,-2.5,-2,-1.5,-1,-0.5,0,0.5,1,1.5,2,2.5,3,3.5,4,4.5,5,5.5,6,6.5,7,7.5,8,8.5,9,9.5,10,10.5,11,11.5,12,12.5,13,13.5,14,14.5,15,15.5,16,16.5,17,17.5,18,18.5,19,19.5,20,20.5,21,21.5,22,22.5,23,23.5,24,24.5,25,25.5,26,26.5,27,27.5,28,28.5,29,29.5,30;v=-20,0,20'   # 12-02 사용자: 속도 출력 3 칸 (감속 · 유지 · 가속), 기수 121 칸 그대로 (tools_v11/to_speed3.py)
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
export AIRCOMBAT_MATCH5_P=0.6   # 12-02 15시 사용자 "교수님이랑 똑같은 거로 통일": 대진 비율 나란히 2 : 추격 2 : 정면 1 (40 · 40 · 20 %)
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
export AIRCOMBAT_ENT_TARGET=1.2   # 분리 머리 9,801 칸 (27 칸 0.6 · 1,089 칸 0.94 와 같은 규칙)
export AIRCOMBAT_LOSS_ADV_W=1
export AIRCOMBAT_NORM_FREEZE=1
export AIRCOMBAT_EXP_OPP_EACH=20
export AIRCOMBAT_ACE_ALT_HOLD=1   # 12-01 사용자: ace 도 학습자처럼 고도 2 만 ft 고정 (원본은 상대 고도 x2 를 따라가 고도 띠 밖 실격 -- ace 판 94.5 % 가 실격승)
export AIRCOMBAT_OBS_DROP=C:/aircombat-ab/hunt/s68/obs_drop_time.json   # 12-01 사용자 "시간 필요 없다": 남은 시간 칸 (51) 을 정책망에서 가림, 가치망은 본다
#   같은 날 규칙 봇 bt · bt2 · bt3 · bt4 의 이탈 (교차 뒤 650 kt 로 곧게 도망) 을 다시 붙기로 (my_bt*.py RE_GAIN · gpu/script_bots.py) -- 봇 자리도 이 재시작부터
export AIRCOMBAT_CONT_FIT_OBS=C:/aircombat-ab/hunt/dn_test/obs_main.pt   # 12-01 연속 착취자 평균 머리를 Main 기대 행동에 맞춘 출발 (gpu/exp_heads.cont_fit)
export AIRCOMBAT_RIVAL_SUB=4   # 칸 하나 4 판 -> 좌석당 44 칸 (12-01: 44 판이면 좌석당 4 칸이라 라이벌 자리 ~600 뿐, 절반 줄이기 1,820 명 중 2/3 가 못 앉았다)
export AIRCOMBAT_RIVAL_BF16=1
export AIRCOMBAT_RIVAL_ACTIVE=1
export AIRCOMBAT_RIVAL_SWAP_IT=75
export AIRCOMBAT_RIVAL_REPLAY=0.3
export AIRCOMBAT_RIVAL_PFSP=sq
export AIRCOMBAT_RIVAL_HEAVY='submit_s68_it24600,pool1202_s68_it25220,pool1202_s68_it25600'   # live.json 과 같게 (sync_defaults.py)
export AIRCOMBAT_RIVAL_PIN='submit_s68_it24600,pool1202_s68_it2[345],pool1202_s68_it29100'   # live.json 과 같게 (sync_defaults.py)
export AIRCOMBAT_SYM_KL=0.01   # T5-1 좌우 대칭 학습
export AIRCOMBAT_AUX_PRIV=1   # T4-4 보조 머리가 특권 14 칸 (상대 실제 명령 · 목표 오차) 도 맞힌다
export AIRCOMBAT_EXP_HEADS='h_dense=h=-30,-29.5,-29,-28.5,-28,-27.5,-27,-26.5,-26,-25.5,-25,-24.5,-24,-23.5,-23,-22.5,-22,-21.5,-21,-20.5,-20,-19.5,-19,-18.5,-18,-17.5,-17,-16.5,-16,-15.5,-15,-14.5,-14,-13.5,-13,-12.5,-12,-11.5,-11,-10.5,-10,-9.5,-9,-8.5,-8,-7.5,-7,-6.5,-6,-5.5,-5,-4.5,-4,-3.5,-3,-2.5,-2,-1.5,-1,-0.5,0,0.5,1,1.5,2,2.5,3,3.5,4,4.5,5,5.5,6,6.5,7,7.5,8,8.5,9,9.5,10,10.5,11,11.5,12,12.5,13,13.5,14,14.5,15,15.5,16,16.5,17,17.5,18,18.5,19,19.5,20,20.5,21,21.5,22,22.5,23,23.5,24,24.5,25,25.5,26,26.5,27,27.5,28,28.5,29,29.5,30;v=-20,-15,-10,-5,0,5,10,15,20|h_cont=cont|c_press=cont'   # 출력층 착취자 다섯 (이름=격자 | cont)
# 12-02 사용자: 학습률 바닥 2e-5 -> 5e-5 (새 대회 규칙에 빨리 맞추게, FP8 감시가 업데이트가 너무 작다고 5,020 이터째 경고)
R=/c/aircombat-ab/hunt/s68
V=/c/aircombat-ab/hunt/reward_v20   # 12-02 사용자 "우리 리워드 다 떼고 승패무 + 타격 · 피격 (피격 = 타격의 1/10), 범용성 있게" (전 reward_v105: 잠재 함수 · 사거리 가점 · 6 시 · 정면 · 도주 감점 · 바닥 여유)
cd /c/aircombat-rl-private/student
n=$(ls $R/train_*.log 2>/dev/null | wc -l)
while [ ! -f $R/STOP ]; do
  n=$((n+1))
  if [ -f $R/s68/last.zip ]; then SRC="--resume s68"; else SRC="--run s68 --obs-version 11 --bc C:/aircombat-ab/hunt/s68/s68_init_v11.zip"; fi
  echo "== 시작 $n $(date +%m-%d\ %T) $SRC" | tee -a $R/restarts.txt
  PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=$V/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$V/plugin_v20.py AIRCOMBAT_EXP_REWARD_FILE=$V/exploiters.yaml \
  "$PY" -u C:/aircombat-ab/comp/run_capped.py --team M15 -- --seed 0 $SRC \
    --runs-dir $R --envs 130944 --n-steps 30 --steps 1000000000000 --v2-net-arch 512,512 --rivals /c/aircombat-ab/hunt/rivals_leaders_1201 \
    --seats 372 --exp-seats 21 --rival-seats 75 --exploiters mirror_a,cautious,aggro,mirror_c,h_dense,h_cont,c_press --n-epochs 2 \
    --log-envs 256 --v1-fixed off --v2-fixed off --bot-seats bt3=2,bt4=2,bt5=4   --ace-seats 1 --perm-every off --stagger --no-league-mix \
    --lr-decay 1:0.0001 > $R/train_$n.log 2>&1 &
  pid=$!
  wait $pid
  sleep 30
done
