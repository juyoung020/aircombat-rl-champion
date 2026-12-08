#!/bin/bash
# 이터 기준 평가: <실행폴더>/v2obs/last.json 의 이터가 EVAL_EVERY_IT (기본 100, w64 약 2 분) 배수를 넘을 때마다
# last.zip 을 떠서 ace · 연습1 · 연습2 · 검증 모델 6 개 · 과거 모델(hunt/val_past)과 10 판씩 (시드 EVAL_SEEDS=5 x 좌석 2, 결정론, 작업자 EVAL_PROCS=16 (작업자 하나가 메모리 약 1 GB -- 30 개에 심사까지 겹치면 커밋 한도가 찬다)).
# 11-21: 시드를 평가마다 돌린다 (10 번 주기, 5 x 10 = 출발 50 가지) -- 전에는 매번 같은 출발 10 개라 한 상대의 몇 출발이 무승부로 굳으면 5 번 평균에서도 그대로 40 / 50 무로 찍혔다.
# 사용: eval_iter.sh <실행폴더> <이름>.  결과 <실행폴더>/eval.txt, 스냅샷 <실행폴더>/snaps/<이름>_it<이터>.zip.  멈추기: <실행폴더>/STOP_EVAL
D=$1; NAME=$2; EVERY=${EVAL_EVERY_IT:-100}
cd /c/aircombat-rl-private/student
P="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
T=C:/aircombat-rl-private/templates/project_wvr/players
Z=C:/aircombat-ab/comp/results/round3.zips
mkdir -p $D/snaps
opps=("ace=ace" "연습1=team:$T/policy_01_share" "연습2=team:$T/policy_02_share")
for z in $Z/*.zip; do opps+=("$(basename $z .zip)=$z"); done
for z in /c/aircombat-ab/hunt/val_past/*.zip; do opps+=("$(basename $z .zip)=$z"); done
opps+=("특별_bt3=bt3")   # 11-25 특별 검증: 룰베이스 BT v3 (bt·bt2 는 학습 고정 상대로 가서 뺌, 뷰어에서 따로 묶음)
iters() { grep -o '"iters": *[0-9]*' $D/${RUN:-v2obs}/last.json 2>/dev/null | grep -o '[0-9]*$'; }
it=$(iters); next=$(( ${it:-0} / EVERY * EVERY ))   # 띄우자마자 지금 이터로 한 번 돌린다
echo "이터 기준 평가: $EVERY 이터마다, 다음 $next"
while [ ! -f $D/STOP_EVAL ]; do
  it=$(iters)
  if [ -n "$it" ] && [ "$it" -ge "$next" ]; then
    z=$D/snaps/${NAME}_it$it.zip
    cp $D/${RUN:-v2obs}/last.zip $z
    "$P" -c "import zipfile,sys; sys.exit(zipfile.ZipFile(sys.argv[1]).testzip() is not None)" "$(cygpath -w $z)" || { rm -f $z; sleep 20; continue; }
    echo "### ${NAME}_it$it  ($(date +%m-%d\ %H:%M), 이터 $it)" >> $D/eval.txt
    PYTHONUTF8=1 timeout ${EVAL_TIMEOUT:-300} "$P" -u my_gauntlet.py $z --games ${EVAL_SEEDS:-5} --seed0 $((70000 + (it / EVERY % 10) * ${EVAL_SEEDS:-5})) --procs ${EVAL_PROCS:-16} --opp "${opps[@]}" 2>/dev/null \
      | grep --line-buffered -v "^$\|JSBSim\|startup\|\[JSB" >> $D/eval.txt
    grep -q "^### ${NAME}_it$it " $D/eval.txt && tail -1 $D/eval.txt | grep -q "최악" || echo "  (시간 제한 넘어 끊음)" >> $D/eval.txt
    next=$(( (it / EVERY + 1) * EVERY ))
    echo "$(date +%T) 이터 $it 평가 끝, 다음 $next"
  fi
  sleep 10
done
