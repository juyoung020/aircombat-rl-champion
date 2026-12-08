#!/bin/bash
# k66 (11-27 사용자: "66k에서 다시 학습하자 엔트로피 낮춰서"): x512 이터 66,010 (검증 95 %) 체크포인트에서 이어 학습.
#   x512 와 같은 관측 판 8 · 행동 9 칸 · MLP [512, 512] · 환경 49,152 (65,472 는 판 8 입력 438 칸에 새 코드 버퍼까지 13 GB 를 넘어 OOM, 11-27) · 보상 plugin_x (피해만 0.5 / 0.5 대칭).
#            고정 상대는 ace 4 석 + 연습1 · 연습2 (rivals) 8 석 -- 검증 모델은 학습에 안 쓴다.
# 죽으면 이어받아 다시 띄운다.  멈추기: k66/STOP.  학습 중 제어: k66/k66/live.json
PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
export AIRCOMBAT_ACTION_GRID=legacy   # 66k 와 같은 교수님 9 칸 (전역 기본이 q27 이라 꼭 적는다)
export AIRCOMBAT_FOE_NOTE_DELTAS=1
export AIRCOMBAT_TAIL_START_P=0   # 11-28 사용자: 영상이 꼬리 잡은 채로 시작 -- 대회처럼 전부 정면 10 km 출발 (옛 0.25)
export AIRCOMBAT_TAIL_CHASED_P=0.67
export AIRCOMBAT_TAIL_DIST_M=1200,3500
export AIRCOMBAT_EXP_OPP_EACH=8   # 11-27 사용자 "셀프플레이 꺼줘, 착취자+고정상대로만": 착취자 사본 5 x 8 = 40 석, 라이벌 40 석, 셀프 최소 1 석
export AIRCOMBAT_REST_SEATS=999   # 11-28 사용자 "셀프플레이 1 자리 맞나? 들어왔는데": 쉬는 착취자 좌석이 셀프플레이로 넘어가던 것 막음
R=/c/aircombat-ab/hunt/k66
cd /c/aircombat-rl-private/student
n=$(ls $R/train_*.log 2>/dev/null | wc -l)
while [ ! -f $R/STOP ]; do
  n=$((n+1))
  echo "== 시작 $n $(date +%m-%d\ %T) --resume k66" | tee -a $R/restarts.txt
  PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=$R/reward.yaml AIRCOMBAT_REWARD_PLUGIN=$R/plugin_x.py AIRCOMBAT_EXP_REWARD_FILE=$R/exploiters.yaml \
  "$PY" -u C:/aircombat-ab/comp/run_capped.py --team M -- --seed 0 --resume k66 \
    --runs-dir $R --envs 49152 --steps 1000000000000 --v2-net-arch 512,512 \
    --exploiters mirror_a,mirror_b,cautious,aggro,mirror_c --v1-fixed off --v2-fixed off \
    --ace-seats 4 --rivals $R/rivals --rival-seats 40 --perm-every off --lr-decay 3.6e11:5e-5 --stagger --absorb C:/aircombat-ab/hunt/val_past/to_train/exp_첫교차회피_it35977.zip:100:0.5 > $R/train_$n.log 2>&1 &
  pid=$!
  tail -n +1 -f --pid=$pid $R/train_$n.log
  wait $pid
  sleep 30
done
