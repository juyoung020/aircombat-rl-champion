#!/bin/bash
# 12-02 예비 제출본 -- 풀리그 (상위 100 + 제출본) 2 위 k66_it91800 (s65 리그 사본, 관측 판 8 · 9 칸) 을 제출 형식으로 내보내고
# 교수님 공식 match.py 로 팀6 과 (공식 출발 1 대진 + 다른 씨앗 8 대진, eval_all.sh 와 같은 방식).
M=/c/aircombat-ab/hunt/match5; PY="C:/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
D=$M/players/k66_it91800_rr2
Z=/c/aircombat-ab/hunt/s65/rivals/past_k66_it91800.zip
[ -f $D/policy.py ] || (cd /c/aircombat-rl-private/student && PYTHONUTF8=1 CUDA_VISIBLE_DEVICES="" "$PY" my_submit.py $Z $D)
bash $M/run_match5.sh $D 1 1000000 > /dev/null 2>&1
bash $M/run_match5.sh $D 8 2000000 > /dev/null 2>&1
for s in n1_s1000000 n8_s2000000; do echo "== $s"; for f in $M/out/k66_it91800_rr2_$s/*.txt; do echo "$(basename $f .txt): $(grep 'match ' $f | grep -c 'k66_it91800_rr2 wins') 승 / $(grep -c 'match [0-9]*:' $f) 대진, $(grep '^  total' $f)"; done; done
