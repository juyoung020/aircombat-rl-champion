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
# 11-26 사용자: 학습 고정 상대(ace · 연습1 · 연습2)는 학습 중엔 검증에서 빼고, 졸업하면 재검증으로 (아래 루프에서 매번 판단)
opps=()
for z in $Z/*.zip; do opps+=("$(basename $z .zip)=$z"); done
for z in /c/aircombat-ab/hunt/val_past/*.zip; do opps+=("$(basename $z .zip)=$z"); done
opps+=("bt3=bt3")   # 11-25: 규칙 봇 v3 는 일반 검증 상대 (재검증은 졸업 상대만)
opps+=("bt4=bt4")   # 11-25: 규칙 봇 v4 (v9q 약점 파기, my_bt4.py) 도 일반 검증 상대
# 11-26 사용자: 학습 고정 좌석에 있던 상대를 전부 검증으로 (라이벌 23 · 규칙 봇 bt · bt2).  연습1 · 연습2 · ace 는 위에 이미 있다.
for z in /c/aircombat-ab/hunt/x512/rivals/*.zip; do opps+=("고정_$(basename $z .zip)=$z"); done
opps+=("bt=bt" "bt2=bt2")
iters() { grep -o '"iters": *[0-9]*' $D/${RUN:-v2obs}/last.json 2>/dev/null | grep -o '[0-9]*$'; }
it=$(iters); next=$(( ${it:-0} / EVERY * EVERY ))   # 띄우자마자 지금 이터로 한 번 돌린다
echo "이터 기준 평가: $EVERY 이터마다, 다음 $next"
while [ ! -f $D/STOP_EVAL ]; do
  it=$(iters)
  if [ -n "$it" ] && [ "$it" -ge "$next" ]; then
    z=$D/snaps/${NAME}_it$it.zip
    cp $D/${RUN:-v2obs}/last.zip $z
    "$P" -c "import zipfile,sys; sys.exit(zipfile.ZipFile(sys.argv[1]).testzip() is not None)" "$(cygpath -w $z)" || { rm -f $z; sleep 20; continue; }
    # 재검증 (11-25): 학습에서 졸업한 고정 상대만 (hunt/recheck/*.zip, recheck/bots.txt).  매번 다시 읽는다 (졸업이 학습 중에 생긴다)
    ropps=()
    # 이 실행의 학습 고정 상대: train.sh 의 --ace-seats (0 이면 없음) · --rivals 폴더의 연습 정책.  학습 중이면 검증에서 빼고, 아니면 재검증
    acs=$(grep -o -- "--ace-seats [0-9]*" $D/train.sh 2>/dev/null | grep -o "[0-9]*$")
    rv=$(grep -o -- "--rivals [^ ]*" $D/train.sh 2>/dev/null | awk '{print $2}'); rv=${rv//\$R/$D}
    [ "${acs:-0}" -gt 0 ] || ropps+=("재검_ace=ace")
    for k in 1 2; do [ -n "$rv" ] && [ -d "$rv/policy_0${k}_share" ] || ropps+=("재검_연습$k=team:$T/policy_0${k}_share"); done
    # 퀵스타터 (11-26 사용자): 학습에 잠깐 올라간 검증 모델도 검증은 그대로 돈다 -- 빼지 않는다
    fopps=("${opps[@]}")
    for rz in /c/aircombat-ab/hunt/recheck/*.zip; do [ -f "$rz" ] && ropps+=("재검_$(basename "$rz" .zip)=$rz"); done
    for b in $(cat /c/aircombat-ab/hunt/recheck/bots.txt 2>/dev/null); do ropps+=("재검_$b=$b"); done
    echo "### ${NAME}_it$it  ($(date +%m-%d\ %H:%M), 이터 $it)" >> $D/eval.txt
    PYTHONUTF8=1 timeout ${EVAL_TIMEOUT:-300} "$P" -u my_gauntlet.py $z --games ${EVAL_SEEDS:-5} --seed0 $((70000 + (it / EVERY % 10) * ${EVAL_SEEDS:-5})) --procs ${EVAL_PROCS:-16} --opp "${fopps[@]}" "${ropps[@]}" 2>/dev/null \
      | grep --line-buffered -v "^$\|JSBSim\|startup\|\[JSB" >> $D/eval.txt
    grep -q "^### ${NAME}_it$it " $D/eval.txt && tail -1 $D/eval.txt | grep -q "최악" || echo "  (시간 제한 넘어 끊음)" >> $D/eval.txt
    next=$(( (it / EVERY + 1) * EVERY ))
    echo "$(date +%T) 이터 $it 평가 끝, 다음 $next"
  fi
  sleep 10
done
