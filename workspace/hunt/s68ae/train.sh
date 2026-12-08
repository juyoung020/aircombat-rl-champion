#!/bin/bash
# s68ac (12-03 사용자 "다른 곳에서는 쫓김 · 쫓음 학습할 거야") -- s68ab (이 PC 에서 도는 나란히 이어 학습) 와 같은 설정에 출발만 추격.
#   s68 이터 24,600 (12-02 07:44 제출본, 가중치 + 옵티마이저 상태) 에서 이어서.  착취자 없음 -- GPU 를 Main 에 몰아준다.
#   출발 = 추격만 (AIRCOMBAT_MATCH5_P=1 · MATCH5_HEADON_P=0, 쫓음 · 쫓김 반반 = AIRCOMBAT_MATCH5_SIDE_P 기본 0.5, 공식 출발값 50 %)
#   상대 = 골라 둔 보편형 107 + ext_team (hunt/b13r/rivals, 팀6 자리 3 배) + 봇 16 (pursuit 4 · lead 4 · bt3 2 · bt4 2 · bt5 4) + ace 4 + 자가대전 1 (live.json)
#   규칙 · 보상 = 지금 대회 (교수님 도주 규칙 30 초 매번 패 · 체력 판정, 보상 reward_v20 승패무 + 타격 · 피격)
# 준비 (docs/나란히_추격_이어학습_1203.md): 릴리스 models-1203 의 misc_runtime.zip · hunt_b13r_rivals.zip · val_opponents.zip 을 $AB 에 푼다.
#   AIRCOMBAT_AB    모델 · 실행 폴더 뿌리 (AIRCOMBAT_AB_ROOT 도 같다.  기본 윈도 /c/aircombat-ab, 리눅스 $HOME/aircombat-ab)
#   AIRCOMBAT_REPO  이 저장소 (기본 이 파일의 두 단계 위)
#   AIRCOMBAT_PY    파이썬 (기본 윈도 python3, 리눅스 conda env aircombat-cu -> ~/.venvs/aircombat-cu -> python3)
#   S68AC_RUN (S68_RUN)  실행 이름 (기본 s68ac).  S68_SIDE_P  추격에서 쫓기는 몫 (기본 0.5, 0 쫓음만 · 1 쫓김만).  S68_HEADON_P  추격 대신 정면 몫 (기본 0, 정면만 = 1 -- 이때 S68_RUN 도 바꾼다)
#   S68AC_INIT      새 실행의 시작 체크포인트 (기본 $AB/hunt/keep/s68_it24600_submitted.zip -- `--bc` 는 SB3 set_parameters 로
#                   정책 가중치 + 옵티마이저 상태를 싣는다.  이터 · 스텝 수는 0 부터).  last.zip 이 생긴 뒤에는 안 쓰인다 (--resume)
#   S68_ARGS        train_gpu.py 에 덧붙일 인자 (뒤에 붙으니 같은 인자는 덮어쓴다.  예 "--v2-fp8 off")
#   S68_ENVS        환경 수, 372 의 배수 (기본 130,944 = 16 GB 카드.  12 GB 면 65,472 부터)
# 죽으면 이어받아 다시 띄운다.  멈추기: $AB/hunt/s68ac/STOP.  검증 루프 val.sh, 뷰어 python student/viewer/server.py --runs $AB/hunt/s68ac
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) AB=${AIRCOMBAT_AB_ROOT:-${AIRCOMBAT_AB:-/c/aircombat-ab}}; PY=${AIRCOMBAT_PY:-${PYTHON:-python3}} ;;
  *) AB=${AIRCOMBAT_AB_ROOT:-${AIRCOMBAT_AB:-$HOME/aircombat-ab}}   # 리눅스 (12-03 포팅): ROS 등의 PYTHONPATH 가 섞이면 다른 numpy · torch 가 잡힌다
     unset PYTHONPATH
     # 12-03 리눅스 (torch 2.13): 라이벌 CUDA 그래프를 끈다.  live.json 으로 좌석이 바뀌어 라이벌 그래프 (전용 풀) 를 지우면 갱신 그래프가
     # 그 풀 안 메모리 (같은 녹화 스트림의 cuBLAS 작업 공간으로 추정) 에 써서 GPU MMU 오류 (Xid 31) -> 세그멘테이션 오류로 죽었다.
     # 라이벌만 eager 로 돌리면 갱신 그래프를 켠 채 반영 뒤 8 분 (이터 110 -> 174) 정상, 롤아웃 속도 차이 없음 (3060, 약 44 만/s).
     export AIRCOMBAT_RIVAL_GRAPH=${AIRCOMBAT_RIVAL_GRAPH:-0}
     PY=${AIRCOMBAT_PY:-${PYTHON:-}}
     for c in "$HOME/miniconda3/envs/aircombat-cu/bin/python" "$HOME/anaconda3/envs/aircombat-cu/bin/python" "$HOME/.venvs/aircombat-cu/bin/python"; do
       [ -z "$PY" ] && [ -x "$c" ] && PY=$c
     done
     PY=${PY:-python3} ;;
esac
REPO=${AIRCOMBAT_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
ENVS=${S68_ENVS:-130944}
RUN=${S68AC_RUN:-${S68_RUN:-s68ac}}   # 실행 이름 (= $AB/hunt/<이름> 묶음 폴더 · 실행 폴더 · snaps · live.json).  정면판 · 쫓음/쫓김 분리판은 다른 이름으로
mkdir -p "$AB/hunt/$RUN"
# 뷰어 (obs_api · server) 가 묶음 폴더의 train.sh 에서 OBS_DROP · 착취자 설정을 읽는다 -- 실행 이름이 저장소 hunt/<이름> 과 달라도 찾게 이 스크립트를 가리켜 둔다
[ -e "$AB/hunt/$RUN/train.sh" ] || ln -s "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/train.sh" "$AB/hunt/$RUN/train.sh" 2>/dev/null
export AIRCOMBAT_ACTION_GRID="$(cat $AB/hunt/sft/grid_s68_it24600.txt)"   # 제출본 격자 기수 121 x 속도 81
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
export AIRCOMBAT_MATCH5_P=1   # 추격만 (정면 0)
export AIRCOMBAT_MATCH5_HEADON_P=${S68_HEADON_P:-0}   # 추격 대 정면 몫.  정면만 학습하려면 S68_HEADON_P=1 S68_RUN=<새 이름> (SIDE_P 0.5 = 정면 동 · 서 반반)
export AIRCOMBAT_MATCH5_SIDE_P=${S68_SIDE_P:-0.5}   # 추격에서 학습자가 쫓기는 몫 -- 쫓음 · 쫓김 반반.  S68_SIDE_P=0 쫓음만 · 1 쫓김만 (실행 둘로 나눌 때)
export AIRCOMBAT_MATCH5_EXACT_P=${S68_EXACT_P:-0.5}   # S68_EXACT_P=0 이면 매 판 교수님 config 흔들기만 (공식 고정 출발 없음). 12-02 15시 사용자 "오버피팅": 공식 대진 출발 그대로 (match.py 기본 seed0, 모든 대진 같은 흔들림) 50 %, 나머지는 교수님 config 흔들기 (기수 +-10 도 · 속도 +-10 %)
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
export AIRCOMBAT_EXP_OPP_EACH=20
export AIRCOMBAT_ACE_ALT_HOLD=1   # 12-01 사용자: ace 도 학습자처럼 고도 2 만 ft 고정 (원본은 상대 고도 x2 를 따라가 고도 띠 밖 실격 -- ace 판 94.5 % 가 실격승)
export AIRCOMBAT_OBS_DROP=$AB/hunt/s68/obs_drop_time.json   # 12-01 사용자 "시간 필요 없다": 남은 시간 칸 (51) 을 정책망에서 가림, 가치망은 본다
#   같은 날 규칙 봇 bt · bt2 · bt3 · bt4 의 이탈 (교차 뒤 650 kt 로 곧게 도망) 을 다시 붙기로 (my_bt*.py RE_GAIN · gpu/script_bots.py) -- 봇 자리도 이 재시작부터
export AIRCOMBAT_CONT_FIT_OBS=$AB/hunt/dn_test/obs_main.pt   # 12-01 연속 착취자 평균 머리를 Main 기대 행동에 맞춘 출발 (gpu/exp_heads.cont_fit)
export AIRCOMBAT_RIVAL_SUB=4   # 칸 하나 4 판 -> 좌석당 44 칸 (12-01: 44 판이면 좌석당 4 칸이라 라이벌 자리 ~600 뿐, 절반 줄이기 1,820 명 중 2/3 가 못 앉았다)
export AIRCOMBAT_RIVAL_BF16=1
# 12-03 사용자 "타계열 받아둔 거 하나 더": 다른 팀 챔피언 ext_team (33 칸 관측, gpu/share_rival.MCObs) 을 상대 폴더에 -- wrappers.py 가 있어야 리그가 알아본다
#   (12-03 리눅스 포팅) 원본 파일이 없으면 복사하지 않고 넘어간다 -- 전에는 빈 폴더가 남아 다음 시작부터 복사를 건너뛰고 라이벌 수에도 셌다
MC=$AB/hunt/ext_models/ext_team; MR=$AB/hunt/b13r/rivals/ext_team
if [ ! -f $MR/policy_net.zip ]; then
  if [ -f $MC/policy_net.zip ] && [ -f $MC/wrappers.py ] && [ -f $MC/policy.py ]; then
    # 두 실행이 같은 $AB 에서 동시에 시작해도 반쯤 복사된 폴더를 읽지 않게 임시 폴더에 채운 뒤 한 번에 옮긴다
    T=$MR.tmp.$$; mkdir -p $T && cp $MC/policy.py $MC/wrappers.py $MC/policy_net.zip $T/ && { mv -T $T $MR 2>/dev/null || rm -rf $T; }
  else
    rmdir $MR 2>/dev/null; echo "!! ext_team 없음 ($MC) -- 이번 시작은 ext_team 없이 (릴리스 val_opponents.zip 을 \$AB 에 풀면 다음 시작부터 들어간다)"
  fi
fi
# 12-03 사용자 "쫓김 · 쫓음이 서로서로 학습 풀에 들어가면 좋을 듯, 적게": 실행마다 상대 폴더를 따로 (S68_RIVALS) -- 공용 107 + ext_team 을
# 링크로 두고 상대 실행의 최신 검증 사본 하나 (`cross_<실행>.zip`) 를 더한다 (hunt/s68ac/cross_sync.sh 가 갈아 끼움).  없으면 공용 폴더 그대로
RV=${S68_RIVALS:-$AB/hunt/b13r/rivals}
# 12-03: 라이벌 좌석 기본 351 (전 330) -- 남는 자가대전이 시작부터 1 석.  자가대전 좌석은 체크포인트에 안 남아 330 이면 재시작마다 22 석으로 돌아가
# 첫 이터에 live.json 이 1 석으로 다시 앉히는 순간 메모리가 튀어 12 GB 카드에서 OOM 이 되풀이됐다
export AIRCOMBAT_RIVAL_ACTIVE=$(( $(ls $RV/*.zip | wc -l) + $(ls $RV/*/policy_net.zip 2>/dev/null | wc -l) ))   # 골라 둔 107 + ext_team 전부 동시에
export AIRCOMBAT_RIVAL_SWAP_IT=75
export AIRCOMBAT_RIVAL_REPLAY=0.3
export AIRCOMBAT_RIVAL_PFSP=sq
export AIRCOMBAT_RIVAL_HEAVY='t6_team'   # 팀6 자리 3 배
export AIRCOMBAT_SYM_KL=0.01   # T5-1 좌우 대칭 학습
export AIRCOMBAT_AUX_PRIV=1   # T4-4 보조 머리가 특권 14 칸 (상대 실제 명령 · 목표 오차) 도 맞힌다
export AIRCOMBAT_EXP_HEADS='h_dense=h=-30,-29.5,-29,-28.5,-28,-27.5,-27,-26.5,-26,-25.5,-25,-24.5,-24,-23.5,-23,-22.5,-22,-21.5,-21,-20.5,-20,-19.5,-19,-18.5,-18,-17.5,-17,-16.5,-16,-15.5,-15,-14.5,-14,-13.5,-13,-12.5,-12,-11.5,-11,-10.5,-10,-9.5,-9,-8.5,-8,-7.5,-7,-6.5,-6,-5.5,-5,-4.5,-4,-3.5,-3,-2.5,-2,-1.5,-1,-0.5,0,0.5,1,1.5,2,2.5,3,3.5,4,4.5,5,5.5,6,6.5,7,7.5,8,8.5,9,9.5,10,10.5,11,11.5,12,12.5,13,13.5,14,14.5,15,15.5,16,16.5,17,17.5,18,18.5,19,19.5,20,20.5,21,21.5,22,22.5,23,23.5,24,24.5,25,25.5,26,26.5,27,27.5,28,28.5,29,29.5,30;v=-20,-15,-10,-5,0,5,10,15,20|h_cont=cont|c_press=cont'   # 출력층 착취자 다섯 (이름=격자 | cont)
# 12-02 사용자: 학습률 바닥 2e-5 -> 5e-5 (새 대회 규칙에 빨리 맞추게, FP8 감시가 업데이트가 너무 작다고 5,020 이터째 경고)
R=$AB/hunt/$RUN
V=${S68_REWARD:-$AB/hunt/reward_v20}; VP=${S68_PLUGIN:-plugin_v20.py}   # 12-03: 보상 폴더 · 플러그인을 S68_REWARD · S68_PLUGIN 으로 (쫓김 = hunt/s68ac/reward_v21 · plugin_v21.py). 12-02 사용자 "우리 리워드 다 떼고 승패무 + 타격 · 피격 (피격 = 타격의 1/10), 범용성 있게" (전 reward_v105: 잠재 함수 · 사거리 가점 · 6 시 · 정면 · 도주 감점 · 바닥 여유)
cd "$REPO/student"
n=$(ls $R/train_*.log 2>/dev/null | wc -l)
while [ ! -f $R/STOP ]; do
  n=$((n+1))
  if [ -f $R/$RUN/last.zip ]; then SRC="--resume $RUN"; else SRC="--run $RUN --obs-version 11 --bc ${S68AC_INIT:-$AB/hunt/keep/s68_it24600_submitted.zip}"; fi
  echo "== 시작 $n $(date +%m-%d\ %T) $SRC" | tee -a $R/restarts.txt
  PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=$V/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$V/$VP AIRCOMBAT_EXP_REWARD_FILE=$V/exploiters.yaml \
  "$PY" -u "$REPO/hunt/comp/run_capped.py" --team auto -- --seed 0 $SRC \
    --runs-dir $R --envs $ENVS --n-steps 30 --steps 1000000000000 --v2-net-arch 512,512 --rivals $RV \
    --seats 372 --rival-seats 351 --exploiters "" --n-epochs 2 \
    --log-envs 256 --v1-fixed off --v2-fixed off --bot-seats bt3=2,bt4=2,bt5=4,pursuit=4,lead=4 --ace-seats 4 --perm-every off --stagger --no-league-mix \
    --lr-decay 1:0.0001 ${S68_ARGS:-} > $R/train_$n.log 2>&1 &
  pid=$!
  wait $pid
  sleep 30
done
