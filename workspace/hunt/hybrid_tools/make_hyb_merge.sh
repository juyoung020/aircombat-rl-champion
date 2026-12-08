#!/bin/bash
# 출발별 모델을 바꿔 끼운 하이브리드를 만들고 제출 직전까지 (12-03 사용자 "다른 곳에서 레전드 모델 -- 정면 100 % · 쫓음 잘하는 거 오면 합칠 준비").
#
#   bash make_hyb_merge.sh <이름> [--abeam Z] [--behind Z] [--ahead Z] [--headon Z]
#     Z = 체크포인트 (SB3 학습 zip) 경로, 또는 gh:<자산 이름> / gh:<태그>/<자산 이름> (GitHub 릴리스에서 받아 hunt/legend/ 에 둔다, 태그 기본 models-1203)
#     안 준 출발은 지금 제출본 (후보 H) 그대로: 나란히 s68ab_it500 · 쫓음 chase_behind_final · 쫓김 chase_ahead_hit_final · 정면 headon_final
#   예: bash make_hyb_merge.sh hybL --headon gh:headon_legend.zip --behind gh:chase_legend.zip
#
# 하는 일 (차례로, 로그 hunt/hybrid/make_<이름>.log):
#   1. 하이브리드 폴더 hunt/hybrid/<이름> (+ .json) -- 모델마다 체크포인트 안 자기 격자로 (my_submit_hybrid.ckpt_grid), 관측 판 2 · 8 · 9 · 11 · 13
#   2. 행동 일치 검사 (교수님 match.py 실제 판 vs 출발별 담당 모델 단독 제출, ace)
#   3. 원본 ace 100 판 (ace_orig.sh) · 4. 64 상대 공식 대진 (gauntlet_c64.sh) -> 지금 제출본 hybH 와 비교 (gauntlet_c64_tally.py)
#   5. 제출 폴더 C:/aircombat-ab/submit_<이름>/2024130045_JuyoungKim (+ nickname 종이비행기, zip) · 깨끗한 교수님 환경 상대 7 한 대진씩
#   LXP 업로드는 하지 않는다 (사용자 확인 뒤).
set -u
NM=${1:?이름}; shift
H=/c/aircombat-ab/hunt; PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
AB=$H/s68ab/snaps/s68ab_it500.zip
BE=$H/sft/chase_behind/snaps/chase_behind_final.zip
AH=$H/sft/chase_ahead_hit/snaps/chase_ahead_hit_final.zip
HO=$H/sft/headon/snaps/headon_final.zip
get() {   # gh:<태그>/<자산> 이면 받아서 경로를 돌려준다
  local z=$1
  if [[ $z == gh:* ]]; then
    local spec=${z#gh:} tag=models-1203 asset
    if [[ $spec == */* ]]; then tag=${spec%%/*}; asset=${spec#*/}; else asset=$spec; fi
    mkdir -p $H/legend
    gh release download "$tag" -R juyoung020/aircombat-rl-private -p "$asset" -D $H/legend --clobber >&2 || { echo "받기 실패: $z" >&2; exit 1; }
    z=$H/legend/$asset
  fi
  [ -f "$z" ] || { echo "파일 없음: $z" >&2; exit 1; }
  echo "$z"
}
while [ $# -gt 0 ]; do
  case $1 in
    --abeam) AB=$(get "$2"); shift 2 ;;
    --behind) BE=$(get "$2"); shift 2 ;;
    --ahead) AH=$(get "$2"); shift 2 ;;
    --headon) HO=$(get "$2"); shift 2 ;;
    *) echo "모르는 인자 $1"; exit 1 ;;
  esac
done
echo "== $(date +%T) $NM  나란히 $AB | 쫓음 $BE | 쫓김 $AH | 정면 $HO"
cd /c/aircombat-rl-private/student
rm -rf $H/hybrid/$NM
PYTHONUTF8=1 "$PY" my_submit_hybrid.py "$(cygpath -m $AB)" "$(cygpath -m $BE)" "$(cygpath -m $AH)" "$(cygpath -m $HO)" C:/aircombat-ab/hunt/hybrid/$NM 2>&1 | tail -8
[ -f $H/hybrid/$NM/policy_net.zip ] || { echo "== 만들기 실패"; exit 1; }
echo "== $(date +%T) 행동 일치 검사"
PYTHONUTF8=1 "$PY" my_submit_hybrid_check.py C:/aircombat-ab/hunt/hybrid/$NM ace 2>&1 | tail -3
cd $H/match5
"$PY" - "$NM" <<'EOF'
import json, sys, pathlib
p = pathlib.Path("gauntlet_c64_models.json"); d = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
d.setdefault(sys.argv[1], f"후보 {sys.argv[1]}"); p.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
EOF
echo "== $(date +%T) 원본 ace 100 판"
bash ace_orig.sh C:/aircombat-ab/hunt/hybrid/$NM
PYTHONUTF8=1 "$PY" ace_orig_tally.py 2>&1 | grep -A7 "== .*$NM\|== 후보 H ("
echo "== $(date +%T) 64 상대 공식 대진"
(PYTHONUTF8=1 nohup "$PY" gauntlet_c64_viewer.py --loop > gauntlet_c64_viewer_$NM.log 2>&1 &)
GPAR=${GPAR:-12} bash gauntlet_c64.sh C:/aircombat-ab/hunt/hybrid/$NM
PYTHONUTF8=1 "$PY" gauntlet_c64_tally.py hybH $NM 2>&1 | head -12
echo "== $(date +%T) 제출 폴더 · 깨끗한 교수님 환경"
S=/c/aircombat-ab/submit_$NM; rm -rf $S; mkdir -p $S
cp -r $H/hybrid/$NM $S/2024130045_JuyoungKim; rm -rf $S/2024130045_JuyoungKim/__pycache__; cp $H/hybrid/$NM.json $S/2024130045_JuyoungKim.json
printf '종이비행기\n' > $S/2024130045_JuyoungKim/nickname.txt
(cd $S && "$PY" -c "import shutil; shutil.make_archive('2024130045_JuyoungKim', 'zip', '.', '2024130045_JuyoungKim')")
cp -r /c/aircombat-ab/submit_hybF/clean $S/clean; rm -rf $S/clean/templates/project_wvr/players/2024130045_JuyoungKim
cp -r $S/2024130045_JuyoungKim $S/clean/templates/project_wvr/players/; cp /c/aircombat-ab/submit_hybF/run_one.py $S/clean/templates/project_wvr/
cd $S/clean/templates/project_wvr
for o in ace pursuit lead circler evader players/policy_01_share players/policy_02_share; do
  PYTHONUTF8=1 CUDA_VISIBLE_DEVICES="" "$PY" run_one.py $o --n 1 > $S/check_$(basename $o).txt 2>&1 &
done
wait
for f in $S/check_*.txt; do echo "  $(basename $f .txt): $(grep -E 'match 1:' $f | sed 's/^ *//') | $(grep -E '새어|Traceback' $f | tail -1)"; done
echo "== $(date +%T) 끝 -- 제출 zip $S/2024130045_JuyoungKim.zip (LXP 업로드는 사용자 확인 뒤)"
