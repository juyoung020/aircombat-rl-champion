#!/bin/bash
# 검증 루프 (11-26 사용자: "뷰어 검증이 너무 느리다") -- MAIN_EVERY 이터마다 지금 Main (`<실행>/<실행>/last.zip`) 을
# 검증 상대 전부와 결정론 맞대결해 표를 <실행>/eval.txt 에 이어 붙인다 (뷰어 검증 표가 그대로 읽는다).  검증한 zip 은
# <실행>/snaps/<실행>_it<이터>.zip 으로 남는다.
# 맞대결은 GPU 상주 서버 (`student/gpu/val_kernel.py serve`, 우리 CUDA 시뮬) -- 상대 · 그래프는 서버가 한 번만 만들고
# 회차마다 zip 만 보낸다.  상대마다 64 판 (출발 32 x 좌석 2, VAL_GAMES), 결정론.
# 사용: val_loop.sh <실행 이름>.  멈추기: hunt/<실행>/STOP_EVAL
RN=${1:?실행 이름}; H=/c/aircombat-ab/hunt; D=$H/$RN; RD=$D/$RN
LOCK=$D/.val_loop.pid
if [ -f $LOCK ] && kill -0 "$(cat $LOCK)" 2>/dev/null; then echo "이미 돌고 있다 (pid $(cat $LOCK))"; exit 0; fi
echo $$ > $LOCK
cd /c/aircombat-rl-private/student
P="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
GAMES=${VAL_GAMES:-64}
Q=$D/valq; mkdir -p $Q; rm -f $Q/STOP
# 상주 서버 -- 없으면 띄운다 (멈추기: $Q/STOP).  이 스크립트가 끝나도 남아 다음 실행이 그대로 쓴다
serve() {
  if [ -f $Q/server.mpid ] && kill -0 "$(cat $Q/server.mpid)" 2>/dev/null; then return; fi
  PYTHONUTF8=1 nohup "$P" -u -m gpu.val_kernel serve "$Q" >> $D/val_kernel.log 2>&1 &
  echo $! > $Q/server.mpid   # bash (msys) pid -- 서버가 쓰는 server.pid 는 윈도 pid 라 kill -0 이 못 본다
}
# gauntlet <출력 txt> <시드> <제한 초> <zip...> -- <이름=스펙...>  : 요청 하나를 보내고 끝날 때까지 기다린다
gauntlet() {
  local out=$1 seed=$2 lim=$3; shift 3
  serve; rm -f "$out" "$out.done" "$out.games.json"
  PYTHONUTF8=1 "$P" - "$Q" "$out" "$seed" "$GAMES" "$@" <<'PY'
import json, sys, pathlib
q, out, seed, games, *rest = sys.argv[1:]
k = rest.index("--")
r = dict(zips=rest[:k], opps=[o.split("=", 1) for o in rest[k + 1:]], games=int(games), seed=int(seed), out=out)
p = pathlib.Path(q) / f"req_{pathlib.Path(out).stem}.json"
t = p.with_suffix(".tmp"); t.write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8"); t.replace(p)
PY
  local t0=$(date +%s)
  while [ ! -f "$out.done" ]; do
    sleep 2
    [ $(( $(date +%s) - t0 )) -gt $lim ] && { echo "검증 서버 응답 없음 ($lim 초)"; return 1; }
    [ -f $Q/server.mpid ] && kill -0 "$(cat $Q/server.mpid)" 2>/dev/null || serve
  done
}
opps=()
# 12-03: 빈 폴더 (11-27 val_past 의 모델은 전부 학습 상대로 옮겼다) 면 glob 이 그대로 넘어가 검증 서버가 FileNotFoundError -- 있는 파일만
for z in /c/aircombat-ab/comp/results/round3.zips/*.zip; do [ -f "$z" ] && opps+=("$(basename $z .zip)=$z"); done
for z in $H/val_past/*.zip; do [ -f "$z" ] && opps+=("$(basename $z .zip)=$z"); done
opps+=("bt3=bt3" "bt4=bt4")
for z in $H/x512/rivals/*.zip; do [ -f "$z" ] && opps+=("고정_$(basename $z .zip)=$z"); done
opps+=("bt2=bt2")   # 11-26 사용자: 도망형인데 우리가 지지 않는 상대는 뺀다 -- bt (32 판 0 패, 끝 거리 11.9 km)
MAIN_EVERY=${MAIN_EVAL_EVERY:-100}
# 12-03 사용자 "잘못 평가하는 부분 근원적으로 없게": 회차마다 재는 방식 (출발 · 씨앗) 을 머리줄에 남기고, 판별 결과 · 출발 · 끝 방식을
#   val_games/<이름>.{games,starts,ends}.json 으로 둔다 (뷰어 검증 표의 출발 고르기 · 끝 방식 칸 · 재는 방식이 바뀐 줄 표시가 읽는다)
cfg_label() {
  local p=${AIRCOMBAT_MATCH5_P:-0.6} h=${AIRCOMBAT_MATCH5_HEADON_P:-0.3333} sp
  case "$p" in
    0|0.0) sp="나란히만" ;;
    1|1.0) case "$h" in 0|0.0) sp="추격만" ;; 1|1.0) sp="정면만" ;; *) sp="추격 · 정면" ;; esac ;;
    *) sp="대회 비율" ;;
  esac
  echo "$sp · 씨앗 ${VAL_SEED:-회차마다}"
}
CFG=$(cfg_label)
mnext=0
while [ ! -f $D/STOP_EVAL ]; do
  mit=$(grep -o '"iters": *[0-9]*' $RD/last.json 2>/dev/null | grep -o '[0-9]*$')
  if [ -n "$mit" ] && [ "$mit" -ge "$mnext" ]; then
    mkdir -p $D/snaps; z=$D/snaps/${RN}_it$mit.zip; cp $RD/last.zip $z
    t0=$(date +%s)
    gauntlet $D/main_eval.out ${VAL_SEED:-$((80000 + mit))} 600 "$z" -- "${opps[@]}"   # VAL_SEED (12-03): 회차마다 같은 판 -- 이터끼리 바로 비교
    if grep -q "최악" $D/main_eval.out 2>/dev/null; then
      { echo "### ${RN}_it$mit  ($(date '+%m-%d %H:%M'), 이터 $mit, $CFG)"; grep -v "^$\|GPU .* 초" $D/main_eval.out; } >> $D/eval.txt
      mkdir -p $D/val_games
      for k in games starts ends; do [ -f $D/main_eval.out.$k.json ] && cp $D/main_eval.out.$k.json $D/val_games/${RN}_it$mit.$k.json; done
      echo "$(date +%T) 이터 $mit 검증 $(( $(date +%s) - t0 )) 초"
    fi
    mnext=$(( (mit / MAIN_EVERY + 1) * MAIN_EVERY ))
  fi
  sleep 10
done
