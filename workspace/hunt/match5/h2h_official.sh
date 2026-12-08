#!/bin/bash
# 12-02 사용자 "승률 제일 높은 것들이랑 제출본이랑 붙여 봐" -- 교수님 공식 match.py (JSBSim, CPU) 로 제출본 대 스위스 상위 15.
# 상대마다 두 대진: 제출본 red · 제출본 blue (공식 seed0 1,000,000 = 예선 출발 그대로).  CPU 3 개씩 동시.
#   bash h2h_official.sh          결과: h2h_official/<상대>_{subred,subblue}.txt , 요약 h2h_official/summary.txt
H=/c/aircombat-ab/hunt; M=$H/match5; O=$M/h2h_official; mkdir -p $O $M/players
PY="C:/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
SUB=$M/players/s68_it24600
TW=C:/aircombat-rl-private/templates/project_wvr
# 상위 15 원본 zip (스위스 최종 순위 · 목록)
mapfile -t TOP < <(PYTHONUTF8=1 "$PY" - <<'PY'
import csv, json, glob
W = "C:/aircombat-ab/hunt/swiss_1202"
src = {}
for f in glob.glob(W + "/cat_*.jsonl"):
    for l in open(f, encoding="utf-8"):
        c = json.loads(l); src[c["name"]] = c["src"]
rows = list(csv.DictReader(open(W + "/run/all_final.csv", encoding="utf-8-sig")))
for r in [r for r in rows if r["모델"] != "hunt/keep/s68_it24600_submitted"][:15]:
    print(r["모델"].replace("hunt/", "").replace("/snaps/", "/").replace("/", "__") + "\t" + src[r["모델"]])
PY
)
run_one() {
  local nm=$1 z=$2 d=$M/players/sw_$1
  if [ ! -f $d/policy.py ]; then
    (cd /c/aircombat-rl-private/student && PYTHONUTF8=1 CUDA_VISIBLE_DEVICES="" "$PY" my_submit.py "$z" "$d" > $O/${nm}_export.log 2>&1) || { echo "$nm 내보내기 실패"; return; }
  fi
  cd $TW
  grep -q "points (win" $O/${nm}_subred.txt 2>/dev/null || PYTHONUTF8=1 CUDA_VISIBLE_DEVICES="" "$PY" match.py --red "$SUB" --blue "$d" --n 1 --seed0 1000000 > $O/${nm}_subred.txt 2>&1
  grep -q "points (win" $O/${nm}_subblue.txt 2>/dev/null || PYTHONUTF8=1 CUDA_VISIBLE_DEVICES="" "$PY" match.py --red "$d" --blue "$SUB" --n 1 --seed0 1000000 > $O/${nm}_subblue.txt 2>&1
  echo "$(date +%T) $nm 끝"
}
for line in "${TOP[@]}"; do
  line=${line%$'\r'}   # 윈도 파이썬 출력의 줄 끝 \r -- 붙은 채면 경로가 틀린다
  nm=${line%%$'\t'*}; z=${line#*$'\t'}
  run_one "$nm" "$z" &
  while [ $(jobs -r | wc -l) -ge 3 ]; do sleep 2; done
done
wait
{ echo "제출본 s68_it24600 대 스위스 상위 15 -- 공식 match.py (seed0 1,000,000), 판 결과는 red 기준"; echo
  for f in $O/*_subred.txt $O/*_subblue.txt; do
    echo "== $(basename $f .txt)"; grep -A7 "starts " $f | grep -v "^$"; grep "match 1:" $f
  done; } > $O/summary.txt
grep "match 1:" $O/*_sub*.txt | sed 's|.*/||' | cut -c1-160
