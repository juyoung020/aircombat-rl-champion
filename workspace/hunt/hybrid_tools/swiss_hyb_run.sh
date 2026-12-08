# 하이브리드 최종 제출본 D52f 대 스위스 상위 N (공식 match.py, 상대마다 5 대진, seed0 4,000,000)
cd /c/aircombat-ab/hunt/swiss_hyb; PY="/c/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"; N=${1:-50}
PYTHONUTF8=1 "$PY" prep.py $N
WVR=/c/aircombat-rl-private/templates/project_wvr; mkdir -p res
cd $WVR
for d in /c/aircombat-ab/hunt/swiss_hyb/players/*/; do
  o=$(basename $d); f=/c/aircombat-ab/hunt/swiss_hyb/res/$o.txt; [ -s $f ] && grep -q "points (win" $f && continue
  while [ $(jobs -r | wc -l) -ge 12 ]; do sleep 2; done
  PYTHONUTF8=1 CUDA_VISIBLE_DEVICES="" "$PY" match.py --red C:/aircombat-ab/hunt/hybrid/hybD52f --blue $d --n 5 --seed0 4000000 --out > $f 2>&1 &
done; wait
cd /c/aircombat-ab/hunt/swiss_hyb; for f in res/*.txt; do echo "$(basename $f .txt) $(grep 'points (win' $f | sed 's/.*: //')"; done
