#!/bin/bash
# 출발별 파인튜닝 (12-03 사용자 "출발별로 출력이 달라야 -- 스폰 위치에 맞춰 살짝 더 경험량을 늘리면", 제출본 s68 이터 24,600 에서).
#   bash train_one.sh <출발: abeam | chase_behind | chase_ahead | headon> [이터 수 = 200]
#   - 시작: 제출본 (hunt/keep/s68_it24600_submitted.zip, 관측 판 11, 기수 121 x 속도 81 분리 머리) 을 --bc 로 새 실행 sft/<출발>
#   - 출발: 그 출발만 (나란히 = 두 좌석 반반, 추격 = 역할 하나 고정 AIRCOMBAT_MATCH5_SIDE_P, 정면 = 두 좌석 반반), 공식 출발 그대로 50 %
#   - 규칙: 지금 대회 그대로 (조준 x 후방 피해 · 도주 30 초 · 체력 판정) -- 나머지 설정은 s68 train.sh 그대로 가져온다 (격자 · 분리 머리 ·
#           관측 가림 · 대칭 · 보조 머리 · 엔트로피 목표)
#   - 보상: 승 +1 · 무 0 · 패 -1 (hunt/reward_wdl)
#   - 학습률: 3e-5 고정 (s68 바닥 1e-4 의 0.3 배) -- 착취자 없음, 상대 = sft/rivals (풀리그 + 팀6, 팀6 자리 3 배.  b13r/rivals 에서 판 13 셋 뺌 -- 판 11 학습의 라이벌 관측이 판 13 을 못 만든다)
#   - 이터 50 마다 last.zip 을 snaps/<출발>_it<N>.zip 으로.  정해진 이터에서 스스로 끝난다.  멈추기: sft/<출발>/STOP
set -u
SP=${1:?출발}; ITERS=${2:-200}
#   덮어쓰기 (12-03 쫓김 2 차): SFT_NAME 실행 이름 (기본 = 출발) · SFT_BC 출발 체크포인트 (기본 제출본) · SFT_REWARD 보상 폴더 (기본 reward_wdl)
NAME=${SFT_NAME:-$SP}; BC=${SFT_BC:-C:/aircombat-ab/hunt/keep/s68_it24600_submitted.zip}
H=/c/aircombat-ab/hunt; R=$H/sft/$NAME; mkdir -p $R/snaps
PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
# s68 설정 (격자 · 분리 머리 · 규칙 · 관측 가림 등) -- 출발 · 착취자 · 라이벌 항목은 아래에서 덮는다
eval "$(grep -E '^export AIRCOMBAT_' $H/s68/train.sh | grep -vE 'RIVAL_(ACTIVE|HEAVY|PIN)|MATCH5_(P|HEADON_P)=|REST_|EXP_|CONT_FIT' | sed 's/   #.*//')"
#   격자는 제출본 당시 것 (기수 121 x 속도 81 -- 지금 s68 train.sh 는 그 뒤 속도 3 칸), 제출본 act_table 에서 복원한 grid_s68_it24600.txt
export AIRCOMBAT_ACTION_GRID="$(cat $H/sft/grid_s68_it24600.txt)"
#   덮어쓰기 (12-03 e2 쫓음 파인튜닝): SFT_FAMILY=other -- 제출본 계열이 아닌 모델 (e2 판 2 · 9 칸 등) 이면 제출본 격자 · 분리 머리 ·
#   관측 가림 (판 11 칸 번호) · 엔트로피 목표를 끈다 (SFT_GRID 가 있으면 그 격자).  SFT_OBS 관측 판 (기본 11) · SFT_ARCH 몸통 (기본 512,512) ·
#   SFT_RIVALS 상대 폴더 (기본 sft/rivals)
OBSV=${SFT_OBS:-11}; ARCH=${SFT_ARCH:-512,512}; RIV=${SFT_RIVALS:-$H/sft/rivals}
#   덮어쓰기 (12-03 나란히 2 차, 사용자 "나란히로만 배우자" -- 1 차 abeam_it150 이 ace · 봇 없이 배워 바로 쫓아오는 상대에게 도주):
#   SFT_RIVAL_SEATS 라이벌 좌석 (기본 371) · SFT_BOTS 룰베이스 봇 좌석 (예 pursuit=12,lead=12, 기본 off) · SFT_ACE ace 좌석 (기본 0)
#   -- 좌석 합 (라이벌 + 봇 + ace) 은 372 - 1 (나머지 1 은 자가대전)
if [ "${SFT_FAMILY:-s68}" != s68 ]; then
  unset AIRCOMBAT_ACTION_FACTOR AIRCOMBAT_OBS_DROP AIRCOMBAT_ENT_TARGET
  export AIRCOMBAT_SYM_KL=0 AIRCOMBAT_AUX_PRIV=0      # 좌우 대칭 학습 · 특권 14 칸 보조 머리는 판 9 계열 전용 (판 2 는 반전표가 없다)
  if [ -n "${SFT_GRID:-}" ]; then export AIRCOMBAT_ACTION_GRID=$SFT_GRID; else unset AIRCOMBAT_ACTION_GRID; fi
fi
export AIRCOMBAT_RIVAL_ACTIVE=$(ls $RIV/*.zip | wc -l) AIRCOMBAT_RIVAL_HEAVY='t6_team'
export AIRCOMBAT_TAIL_START_P=0 AIRCOMBAT_RAND_START_P=0 AIRCOMBAT_START_POS_M=0 AIRCOMBAT_MATCH5_EXACT_P=0.5
case $SP in
  abeam)        export AIRCOMBAT_MATCH5_P=0 ;;
  chase_behind) export AIRCOMBAT_MATCH5_P=1 AIRCOMBAT_MATCH5_HEADON_P=0 AIRCOMBAT_MATCH5_SIDE_P=0 ;;
  chase_ahead)  export AIRCOMBAT_MATCH5_P=1 AIRCOMBAT_MATCH5_HEADON_P=0 AIRCOMBAT_MATCH5_SIDE_P=1 ;;
  headon)       export AIRCOMBAT_MATCH5_P=1 AIRCOMBAT_MATCH5_HEADON_P=1 AIRCOMBAT_MATCH5_SIDE_P=0.5 ;;
  *) echo "출발 이름: abeam | chase_behind | chase_ahead | headon"; exit 1 ;;
esac
ENVS=74400; NST=30
V=${SFT_REWARD:-$H/reward_wdl}
cd /c/aircombat-rl-private/student
if [ -f $R/$NAME/last.zip ]; then SRC="--resume $NAME"; else SRC="--run $NAME --obs-version $OBSV --bc $BC"; fi
echo "== $(date +%m-%d\ %T) $NAME ($SP) $SRC 보상 $V 이터 $ITERS 라이벌 ${SFT_RIVAL_SEATS:-371} 봇 ${SFT_BOTS:-off} ace ${SFT_ACE:-0}" | tee -a $R/restarts.txt
PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=$V/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$V/plugin_wdl.py AIRCOMBAT_EXP_REWARD_FILE=$V/exploiters.yaml \
"$PY" -u C:/aircombat-ab/comp/run_capped.py --team M15 -- --seed 0 $SRC \
  --runs-dir $R --envs $ENVS --n-steps $NST --steps $((ITERS * ENVS * NST)) --v2-net-arch $ARCH --rivals $RIV \
  --seats 372 --exploiters "" --rival-seats ${SFT_RIVAL_SEATS:-371} --bot-seats ${SFT_BOTS:-off} --ace-seats ${SFT_ACE:-0} --n-epochs 2 \
  --log-envs 256 --v1-fixed off --v2-fixed off --perm-every off --stagger --no-league-mix \
  --lr-decay 1:3e-5 > $R/train.log 2>&1 &
pid=$!
# 이터 50 마다 사본
last=0
while kill -0 $pid 2>/dev/null; do
  sleep 15
  [ -f $R/STOP ] && { kill $pid; break; }
  it=$("$PY" -c "import json;print(json.load(open(r'$(cygpath -m $R)/$NAME/last.json'))['iters'])" 2>/dev/null || echo 0)
  if [ "$it" -ge $((last + 50)) ] && [ -f $R/$NAME/last.zip ]; then
    last=$(( it / 50 * 50 )); cp $R/$NAME/last.zip $R/snaps/${NAME}_it${last}.zip; echo "$(date +%T) 사본 it $last (last.json $it)" >> $R/restarts.txt
  fi
done
wait $pid; echo "== $(date +%m-%d\ %T) 끝 (종료 코드 $?)" | tee -a $R/restarts.txt
[ -f $R/$NAME/last.zip ] && cp $R/$NAME/last.zip $R/snaps/${NAME}_final.zip
