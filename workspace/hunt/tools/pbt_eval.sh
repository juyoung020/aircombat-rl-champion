#!/bin/bash
# PBT 검증 적합도 (11-26 사용자: "PBT 는 검증 상대로 판단") -- 학습기가 PBT_VAL_EVERY 이터마다 뜨는 개체 전부
# (<실행>/<실행>/pbt/val/m<k>_it<it>.zip + it<it>.ready) 를 검증 상대 전부와 결정론 맞대결해 <실행>/<실행>/pbt_val.json 에
# 개체별 승 · 무 · 패를 적는다 (학습기가 다음 이터에 읽고 고른다).  적합도 = 검증 + 재검증 상대 전부의 평균 (상대마다 판 수가 같다).
# 맞대결은 GPU 상주 서버 (`student/gpu/val_kernel.py serve`, 우리 CUDA 시뮬) -- 상대 · 그래프는 서버가 한 번만 만들고
# 회차마다 개체 zip 만 보낸다.  상대마다 64 판 (출발 32 x 좌석 2, PBT_EVAL_GAMES), 결정론.  판별 결과
# (`<출력>.games.json`) 를 pbt_val.json 에 같이 적어 학습기가 (상대, 출발, 좌석) 짝으로 비교한다.
# 기존 검증 루프 (eval.sh) 를 대신한다 -- 회차마다 검증 점수 1 등 개체의 표를 eval.txt 에 이어 붙여 뷰어가 그대로 읽는다.
# 사용: pbt_eval.sh <실행 이름>.  멈추기: hunt/<실행>/STOP_EVAL
RN=${1:?실행 이름}; H=/c/aircombat-ab/hunt; D=$H/$RN; RD=$D/$RN; VD=$RD/pbt/val
LOCK=$D/.pbt_eval.pid
if [ -f $LOCK ] && kill -0 "$(cat $LOCK)" 2>/dev/null; then echo "이미 돌고 있다 (pid $(cat $LOCK))"; exit 0; fi
echo $$ > $LOCK
cd /c/aircombat-rl-private/student
P="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
T=C:/aircombat-rl-private/templates/project_wvr/players
GAMES=${PBT_EVAL_GAMES:-64}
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
for z in /c/aircombat-ab/comp/results/round3.zips/*.zip; do opps+=("$(basename $z .zip)=$z"); done
for z in $H/val_past/*.zip; do opps+=("$(basename $z .zip)=$z"); done
opps+=("bt3=bt3" "bt4=bt4")
for z in $H/x512/rivals/*.zip; do opps+=("고정_$(basename $z .zip)=$z"); done
opps+=("bt2=bt2")   # 11-26 사용자: 도망형인데 우리가 지지 않는 상대는 뺀다 -- bt (32 판 0 패, 끝 거리 11.9 km)
# 뷰어 검증 표 (11-26 사용자: "뷰어 검증이 너무 느리다") -- PBT 회차 사이에도 MAIN_EVERY 이터마다 지금 1 등 (last.zip) 하나를 GPU 로 검증해 eval.txt 에
MAIN_EVERY=${MAIN_EVAL_EVERY:-100}
mnext=0
while [ ! -f $D/STOP_EVAL ]; do
  r=$(ls -t $VD/it*.ready 2>/dev/null | head -1)
  if [ -z "$r" ]; then
    mit=$(grep -o '"iters": *[0-9]*' $RD/last.json 2>/dev/null | grep -o '[0-9]*$')
    if [ -n "$mit" ] && [ "$mit" -ge "$mnext" ]; then
      mkdir -p $D/snaps; z=$D/snaps/${RN}_it$mit.zip; cp $RD/last.zip $z
      t0=$(date +%s)
      gauntlet $D/main_eval.out $((80000 + mit)) 600 "$z" -- "${opps[@]}"
      if grep -q "최악" $D/main_eval.out 2>/dev/null; then
        { echo "### ${RN}_it$mit  ($(date '+%m-%d %H:%M'), 이터 $mit)"; grep -v "^$\|GPU .* 초" $D/main_eval.out; } >> $D/eval.txt
        echo "$(date +%T) 이터 $mit 1 등 검증 $(( $(date +%s) - t0 )) 초"
      fi
      mnext=$(( (mit / MAIN_EVERY + 1) * MAIN_EVERY ))
    fi
    sleep 10; continue
  fi
  it=$(basename $r .ready); it=${it#it}
  ropps=()
  acs=$(grep -o -- "--ace-seats [0-9]*" $D/train.sh | grep -o "[0-9]*$")
  [ "${acs:-0}" -gt 0 ] || ropps+=("재검_ace=ace")
  rv=$(grep -o -- "--rivals [^ ]*" $D/train.sh | awk '{print $2}'); rv=${rv//\$R/$D}
  for k in 1 2; do [ -n "$rv" ] && [ -d "$rv/policy_0${k}_share" ] || ropps+=("재검_연습$k=team:$T/policy_0${k}_share"); done
  for rz in $H/recheck/*.zip; do [ -f "$rz" ] && ropps+=("재검_$(basename "$rz" .zip)=$rz"); done
  for b in $(cat $H/recheck/bots.txt 2>/dev/null); do ropps+=("재검_$b=$b"); done
  zs=(); for z in $(ls $VD/m*_it$it.zip | sort -V); do zs+=("$z"); done
  out=$D/pbt_eval_it$it.txt
  echo "$(date +%T) 이터 $it 개체 ${#zs[@]} 검증 시작"
  # GPU 갠틀릿 (11-26 사용자: "검증 상대 + 재검증 상대 전부, GPU 로 딸깍") -- 개체 전부를 한 배치에, 상대마다 출발 32 x 좌석 2 = 64 판
  gauntlet $out $((80000 + it)) ${PBT_EVAL_TIMEOUT:-900} "${zs[@]}" -- "${opps[@]}" "${ropps[@]}"
  PYTHONUTF8=1 "$P" - "$out" "$RD/pbt_val.json" "$it" "$r" "$D/eval.txt" "$RN" <<'PY'
import json, re, sys, time, pathlib
out, vj, it, rdy, ev, rn = sys.argv[1:]
blocks, cur = {}, None
for ln in open(out, encoding="utf-8"):
    m = re.match(r"== .*?m(\d+)_it\d+\.zip", ln)
    if m:
        cur = int(m.group(1)); blocks[cur] = [ln.rstrip("\n")]; continue
    if cur is not None:
        blocks[cur].append(ln.rstrip("\n"))
mem, sc, games = {}, {}, {}
try:
    gj = json.loads(open(out + ".games.json", encoding="utf-8").read())
except (OSError, ValueError):
    gj = {}
for z, rows in gj.items():
    m = re.search(r"m(\d+)_it\d+\.zip", z)
    if m:   # 상대 이름 순으로 이어 붙인 판별 결과 -- 모든 개체가 같은 (상대, 출발, 좌석) 순서
        games[m.group(1)] = "".join(rows[o] for o in sorted(rows))
for k, lines in blocks.items():
    w = d = l = 0
    n = None
    for ln in lines:
        m = re.search(r"상대마다 (\d+) 판", ln)
        if m: n = int(m.group(1))
    for ln in lines:
        m = re.match(r"\s+(\S+)\s+.*\((\d+) : (\d+)\)", ln)
        if not m:
            continue
        a, b = int(m.group(2)), int(m.group(3)); w += a; l += b; d += n - a - b
    if w + d + l and any("최악" in x for x in lines):
        mem[str(k)] = [w, d, l]; sc[k] = (w + 0.5 * d) / (w + d + l)
if not mem:
    print("결과 없음 (시간 제한?)"); sys.exit(0)
p = pathlib.Path(vj)
try:
    st = json.loads(p.read_text(encoding="utf-8"))
except Exception:
    st = {"rounds": []}
st["rounds"].append(dict(it=int(it), changed=open(rdy, encoding="utf-8").read().strip(), members=mem, games=games,
                         time=time.strftime("%Y-%m-%d %H:%M:%S")))
st["rounds"] = st["rounds"][-200:]
for r_ in st["rounds"][:-5]:
    r_.pop("games", None)                  # 판별 결과는 최근 5 회차만 (학습기는 마지막 회차만 읽는다)
tmp = p.with_suffix(".json.tmp"); tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8"); tmp.replace(p)
best = max(sc, key=sc.get)
with open(ev, "a", encoding="utf-8") as f:
    f.write(f"### {rn}_it{it}  ({time.strftime('%m-%d %H:%M')}, 이터 {it}, PBT 개체 {best})\n")
    f.write("\n".join(blocks[best]) + "\n")
print("검증 적합도 " + "  ".join(f"m{k} {100*v:.1f}%" for k, v in sorted(sc.items())) + f"  -> 1 등 m{best}")
PY
  # 다 쓴 스냅샷은 지운다 (1 등만 snaps 에 남긴다)
  mkdir -p $D/snaps
  b=$(tail -50 $D/eval.txt | grep -o "PBT 개체 [0-9]*" | tail -1 | grep -o "[0-9]*$")
  [ -n "$b" ] && cp $VD/m${b}_it$it.zip $D/snaps/${RN}_it$it.zip
  rm -f $VD/m*_it$it.zip $r
  for o in $VD/it*.ready; do [ -f "$o" ] || continue; i=$(basename $o .ready); i=${i#it}; [ "$i" -lt "$it" ] && rm -f $VD/m*_it${i}.zip $o; done   # 밀린 옛 회차는 건너뛴다
done
