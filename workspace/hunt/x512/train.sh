#!/bin/bash
# 본학습 x512 (11-19 23:xx~ 처음부터, 사용자 결정): 관측 판 8 (판 6 + 고도 칸 직선 0~1), 몸통 [512, 512], 무작위 초기화, 환경 65,472.
# 보상 = 승패 1 · 피해 0.5/0.5 + plugin_x.py (서브에이전트 추천: 무승부 -0.5 · 사각 사격 · 위치 우위 · 앞서면 지키기 · 리드각 섞은 선착 조준 · 아래로 들어가기 · 다시 붙기 · 속도 지키기).  착취자 = 정면돌격 · 첫교차회피 · 선회전 · 거북이.
# 상대 = 자기 리그 + ace + 착취자 넷 (exploiters.yaml: 정면 돌격 · 치고 빠지기 · 선회전 · 거북이).  검증 모델은 라이벌로 넣지 않는다 (검증 전용).
# 죽으면 이어받아 다시 띄운다.  멈추기: x512/STOP
PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
# 11-21: 연속 라이벌 (c512 두 판 · 연습2) 의 명령 기록을 델타 그대로 (league.ContRival · vec.FOE_NOTE_DELTAS)
export AIRCOMBAT_FOE_NOTE_DELTAS=1
# 11-21: 판 15 % 를 꼬리 배치로 출발 (절반 쫓김 · 절반 쫓음) -- 그림자 다이브 · 도망자 마무리 학습 (gpu/combat.py TAIL_START_P)
export AIRCOMBAT_TAIL_START_P=0.25
# 11-21 60,0xx: 꼬리 잡힘 시험 (hunt/tail_test.py) 에서 2~2.5 km 뒤 출발 시 turtle 0:10 · headon 0~1:9~10 -- 쫓기는 몫 2/3, 거리 2~3.5 km (1.5 km 는 어느 모델도 20 초 안에 체력 전부 잃어 못 빠져나감)
export AIRCOMBAT_TAIL_CHASED_P=0.67
export AIRCOMBAT_TAIL_DIST_M=1200,3500
S=/c/aircombat-ab/hunt/x512
cd /c/aircombat-rl-private/student
n=$(ls $S/train_*.log 2>/dev/null | wc -l)
while [ ! -f $S/STOP ]; do
  n=$((n+1))
  if [ -f $S/v2obs/last.zip ]; then RUN="--resume v2obs"; else rm -rf $S/v2obs; RUN="--run v2obs --obs-version 8"; fi
  echo "== 시작 $n $(date +%m-%d\ %T) $RUN" | tee -a $S/restarts.txt
  PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=$S/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$S/plugin_x.py AIRCOMBAT_EXP_REWARD_FILE=$S/exploiters.yaml \
  "$PY" -u C:/aircombat-ab/comp/run_capped.py --team M -- --seed 0 $RUN \
    --runs-dir $S --envs 65472 --steps 1000000000000 --v2-net-arch 512,512 --rivals C:/aircombat-ab/hunt/x512/rivals --rival-seats 3 --exploiters mirror_a,mirror_b,cautious,aggro,mirror_c --v1-fixed off --v2-fixed off > $S/train_$n.log 2>&1 &
  # 🔴 학습은 로그 파일에만 쓰고 창은 따라 읽기만 한다 (11-19: `| tee` 로 콘솔에 바로 쓰다 창이 출력을 안 받아 주자
  # print 에서 막혀 학습이 통째로 멈췄다 -- py-spy 로 train_gpu.py 의 print 줄에서 멈춘 것을 봤다).
  pid=$!
  tail -n +1 -f --pid=$pid $S/train_$n.log
  wait $pid
  sleep 30
done
