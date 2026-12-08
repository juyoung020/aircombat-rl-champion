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
GAMES=${VAL_GAMES:-100}   # 12-02: 64 -> 100 (출발 50 가지 x 좌석 2) -- 출발별로 나눠 봐도 칸마다 판 수가 남게
Q=$D/valq; mkdir -p $Q; rm -f $Q/STOP
# 상주 서버 -- 없으면 띄운다 (멈추기: $Q/STOP).  이 스크립트가 끝나도 남아 다음 실행이 그대로 쓴다
serve() {
  if [ -f $Q/server.mpid ] && kill -0 "$(cat $Q/server.mpid)" 2>/dev/null; then return; fi
  # 12-02 새 대회 규칙 -- 학습 설정 ($D/train.sh) 에서 행동 격자 · 분리 머리 · 상대 델타 · ace 고도 · 피해 · 도주를 그대로 가져오고
  # (빠지면 202 칸 분리 머리 모델을 못 올린다: "행동 칸 202 > 32"), 출발만 대회 비율 나란히 : 추격 : 정면 = 2 : 2 : 1 (MATCH5 0.6, 그중 정면 1/3,
  # 꼬리 · 위치 흔들기 · 속도 무작위 끔.  12-02 15시 사용자 "교수님이랑 똑같은 거로 다 통일 (검증 · 학습), 오버피팅": 바둑판 뺌, 공식 대진 출발 그대로 50 %
  # (교수님 match.py 기본 seed0 -- 모든 대진이 같은 흔들림), 나머지는 교수님 config 흔들기 (기수 +-10 도 · 속도 +-10 %, 정면 0)).  판정 플래그는 학습과 같은 보상 판 10.5 플러그인 (옛 "일직선 도주 판정승 = 무" 끔)
  eval "$(grep -E '^export AIRCOMBAT_(ACTION_GRID|ACTION_FACTOR|FOE_NOTE_DELTAS|ACE_ALT_HOLD|DAMAGE|FLEE_LOSS|FOE_FLEE_WIN|OBS_DROP|ROUTE_HEADS)=' $D/train.sh | sed 's/   #.*//')"
  # 12-02 출발별 머리 (b13r) -- 묶음 커널 (val_mlp) 이 갈래 고르기를 모른다 -> 신경망은 torch 경로
  [ -n "${AIRCOMBAT_ROUTE_HEADS:-}" ] && export VAL_MLP=torch
  PYTHONUTF8=1 AIRCOMBAT_TAIL_START_P=0 AIRCOMBAT_SPAWN_SPEED_P=0 AIRCOMBAT_SPAWN_SPEED_P_TAIL=0 AIRCOMBAT_RAND_START_P=0 AIRCOMBAT_START_POS_M=0     AIRCOMBAT_MATCH5_P=0.6 AIRCOMBAT_MATCH5_HEADON_P=0.3333 AIRCOMBAT_MATCH5_EXACT_P=0.5     AIRCOMBAT_REWARD_FILE=C:/aircombat-ab/hunt/reward_v105/reward.yaml AIRCOMBAT_REWARD_PLUGIN=C:/aircombat-ab/hunt/reward_v105/plugin_v10.py     nohup "$P" -u -m gpu.val_kernel serve "$Q" >> $D/val_kernel.log 2>&1 &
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
shopt -s nullglob   # 11-27: val_past 가 비면 "*.zip" 글자 그대로 상대로 들어가 서버가 FileNotFound
opps=()
for z in /c/aircombat-ab/comp/results/round3.zips/*.zip; do opps+=("$(basename $z .zip)=$z"); done
for z in $H/val_past/*.zip; do opps+=("$(basename $z .zip)=$z"); done
opps+=("bt3=bt3" "bt4=bt4" "bt5=bt5")   # 12-02 bt5 = 새 대회 규칙 룰베이스 (my_bt5 · script_bots.BatchBT5)
for z in $H/x512/rivals/*.zip; do opps+=("고정_$(basename $z .zip)=$z"); done
# VAL_SKIP="이름 이름" -- 이 실행과 못 붙는 상대를 뺀다 (11-27 k66: 관측 v8 실행은 관측 v9 상대 past_v9q 를 못 앉힌다)
if [ -n "$VAL_SKIP" ]; then keep=(); for o in "${opps[@]}"; do case " $VAL_SKIP " in *" ${o%%=*} "*) ;; *) keep+=("$o");; esac; done; opps=("${keep[@]}"); fi
opps+=("bt2=bt2")   # 11-26 사용자: 도망형인데 우리가 지지 않는 상대는 뺀다 -- bt (32 판 0 패, 끝 거리 11.9 km)
opps+=("ext_team=team:C:/aircombat-ab/hunt/ext_models/ext_team")   # 11-30 사용자: 외부 팀 모델 (관측 33 · 연속 2 행동, gpu/share_rival MCObs)
MAIN_EVERY=${MAIN_EVAL_EVERY:-100}
mnext=0
while [ ! -f $D/STOP_EVAL ]; do
  mit=$(grep -o '"iters": *[0-9]*' $RD/last.json 2>/dev/null | grep -o '[0-9]*$')
  if [ -n "$mit" ] && [ "$mit" -ge "$mnext" ]; then
    mkdir -p $D/snaps; z=$D/snaps/${RN}_it$mit.zip; cp $RD/last.zip $z
    t0=$(date +%s)
    gauntlet $D/main_eval.out $((80000 + mit)) 600 "$z" -- "${opps[@]}"
    # 12-02 출발별 승률 (뷰어 검증 칸 고르기): 판별 결과 · 판별 출발 종류를 이터마다 남긴다
    mkdir -p $D/val_games
    cp $D/main_eval.out.games.json $D/val_games/${RN}_it$mit.games.json 2>/dev/null
    cp $D/main_eval.out.starts.json $D/val_games/${RN}_it$mit.starts.json 2>/dev/null
    if grep -q "최악" $D/main_eval.out 2>/dev/null; then
      { echo "### ${RN}_it$mit  ($(date '+%m-%d %H:%M'), 이터 $mit)"; grep -v "^$\|GPU .* 초" $D/main_eval.out; } >> $D/eval.txt
      echo "$(date +%T) 이터 $mit 검증 $(( $(date +%s) - t0 )) 초"
    fi
    mnext=$(( (mit / MAIN_EVERY + 1) * MAIN_EVERY ))
  fi
  sleep 10
done
