#!/bin/bash
# 넓은 GPU 검증 (12-03 사용자 "검증에 130 몇 개 모델 있거든, 그거로도 -- 금방 돌릴 수 있잖아") -- 우리 GPU 시뮬 검증 서버 (gpu.val_kernel serve).
#   bash gpu_gauntlet.sh <출력 이름> <판 수> <zip> [zip ...]
#   상대 131 = 팀6 6 (round3.zips) · 봇 bt2 · bt3 · bt4 · bt5 · 고정 착취자 22 (x512/rivals) · ext_team · 풀리그 98 (sft/rivals 에서 팀6 뺌)
#   zip 들은 같은 (상대, 출발, 좌석) 판을 둔다 -> <출력>.games.json (개체 -> 상대 -> 판별 W/D/L) + <출력>.starts.json (판별 출발 글자)
#   -> gpu_compose.py 가 출발마다 다른 zip 을 골라 하이브리드 성적을 맞춘다.
#   규칙: 지금 대회 (s68 train.sh 그대로 + 제출본 격자 121 x 81), 출발 비율 val_loop 와 같다 (대진 0.6 · 그중 정면 1/3 · 공식 출발 그대로 0.5)
H=/c/aircombat-ab/hunt; PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
NAME=${1:?출력 이름}; GAMES=${2:-100}; shift 2
#   GG_FAMILY=other : 제출본 계열이 아닌 모델 (e2 판 2 · k66 판 8 9 칸 등) -- 제출본 격자 · 분리 머리 · 관측 가림 (OBS_DROP, 판 11 칸 번호) 을 끄고
#                     서버도 따로 (큐 valq_other).  9 칸 모델은 GG_GRID 를 비우고, q27 모델은 GG_GRID=q27
FAM=${GG_FAMILY:-s68}; Q=$H/sft/valq$([ "$FAM" = s68 ] || echo "_$FAM"); O=$H/sft/gpu_gauntlet; mkdir -p $Q $O; rm -f $Q/STOP
eval "$(grep -E '^export AIRCOMBAT_' $H/s68/train.sh | grep -vE 'RIVAL_|MATCH5_|REST_|EXP_|CONT_FIT' | sed 's/   #.*//')"
export AIRCOMBAT_ACTION_GRID="$(cat $H/sft/grid_s68_it24600.txt)"
if [ "$FAM" != s68 ]; then unset AIRCOMBAT_ACTION_FACTOR AIRCOMBAT_OBS_DROP AIRCOMBAT_ENT_TARGET; if [ -n "${GG_GRID:-}" ]; then export AIRCOMBAT_ACTION_GRID=$GG_GRID; else unset AIRCOMBAT_ACTION_GRID; fi; fi
export AIRCOMBAT_TAIL_START_P=0 AIRCOMBAT_SPAWN_SPEED_P=0 AIRCOMBAT_SPAWN_SPEED_P_TAIL=0 AIRCOMBAT_RAND_START_P=0 AIRCOMBAT_START_POS_M=0
export AIRCOMBAT_MATCH5_P=0.6 AIRCOMBAT_MATCH5_HEADON_P=0.3333 AIRCOMBAT_MATCH5_EXACT_P=0.5
export VAL_MEM_CAP_MB=${VAL_MEM_CAP_MB:-5000}
cd /c/aircombat-rl-private/student
if ! { [ -f $Q/server.mpid ] && kill -0 "$(cat $Q/server.mpid)" 2>/dev/null; }; then
  PYTHONUTF8=1 AIRCOMBAT_REWARD_FILE=C:/aircombat-ab/hunt/reward_v105/reward.yaml AIRCOMBAT_REWARD_PLUGIN=C:/aircombat-ab/hunt/reward_v105/plugin_v10.py \
    nohup "$PY" -u -m gpu.val_kernel serve "$(cygpath -m $Q)" >> $H/sft/gpu_gauntlet_server.log 2>&1 &
  echo $! > $Q/server.mpid
fi
opps=()
for z in /c/aircombat-ab/comp/results/round3.zips/*.zip; do opps+=("$(basename $z .zip)=$(cygpath -m $z)"); done
opps+=("bt2=bt2" "bt3=bt3" "bt4=bt4" "bt5=bt5")
for z in $H/x512/rivals/*.zip; do opps+=("고정_$(basename $z .zip)=$(cygpath -m $z)"); done
opps+=("ext_team=team:C:/aircombat-ab/hunt/ext_models/ext_team")
#   제출본 계열이 아닌 개체의 서버는 행동 머리가 32 칸 넘는 상대 (s68 분리 머리 · 촘촘 격자 넷) 를 못 싣는다 ("행동 칸 202 > 32") -- 그때는 뺀다
BIG="rr076_s68_snaps_s68_it22300.zip rr083_keep_s68_it24600_submitted.zip rr091_s68_snaps_s68_it16300.zip rr093_s68_snaps_s68_it10900.zip"
for z in $H/sft/rivals/*.zip; do b=$(basename $z); case $b in t6_*) continue;; esac; [ "$FAM" != s68 ] && [[ " $BIG " == *" $b "* ]] && continue; opps+=("$(basename $z .zip)=$(cygpath -m $z)"); done
zips=(); for z in "$@"; do zips+=("$(cygpath -m $z)"); done
OUT=$(cygpath -m $O/$NAME.txt); rm -f $O/$NAME.txt*
PYTHONUTF8=1 "$PY" - "$(cygpath -m $Q)" "$OUT" "$GAMES" "${zips[@]}" -- "${opps[@]}" <<'PY'
import json, sys, pathlib
q, out, games, *rest = sys.argv[1:]
k = rest.index("--")
r = dict(zips=rest[:k], opps=[o.split("=", 1) for o in rest[k + 1:]], games=int(games), seed=0, out=out)
p = pathlib.Path(q) / f"req_{pathlib.Path(out).stem}.json"
t = p.with_suffix(".tmp"); t.write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8"); t.replace(p)
print(f"요청: 개체 {k} · 상대 {len(r['opps'])} · 판 {games}")
PY
until [ -f $O/$NAME.txt.done ]; do sleep 5; done
echo "끝 $(date +%T)"; head -3 $O/$NAME.txt
