#!/bin/bash
# 출발별 파인튜닝본 하나를 팀6 공식 대전으로 잰다 -- 제출본 + 그 출발만 파인튜닝본인 하이브리드 (my_submit_hybrid.py) 를 만들어
# 교수님 match.py (CPU) 공식 출발 1 대진 + 다른 씨앗 8 대진 x 팀6 6 개 (match5/run_match5.sh), 제출본과 같은 집계 (tally_team6.py).
#   bash eval_one.sh <출발> <꼬리표: final | it100 ...> [실행 이름 = 출발]      결과: sft/eval_summary.txt 에 이어 붙임
SP=$1; TAG=$2; RN=${3:-$1}; H=/c/aircombat-ab/hunt; PY="C:/Users/user one/.venvs/aircombat-cu/Scripts/python.exe"
Z=$H/sft/$RN/snaps/${RN}_${TAG}.zip; S=C:/aircombat-ab/hunt/keep/s68_it24600_submitted.zip; NAME=ft_${RN}_${TAG}
[ -f $Z ] || { echo "$Z 없음"; exit 1; }
case $SP in
  abeam) A=$Z B=$S C=$S D=$S ;; chase_behind) A=$S B=$Z C=$S D=$S ;; chase_ahead) A=$S B=$S C=$Z D=$S ;; headon) A=$S B=$S C=$S D=$Z ;;
esac
(cd /c/aircombat-rl-private/student && PYTHONUTF8=1 CUDA_VISIBLE_DEVICES="" "$PY" my_submit_hybrid.py $A $B $C $D $H/hybrid/$NAME > $H/hybrid/$NAME.log 2>&1) || { echo "$NAME 만들기 실패"; exit 1; }
bash $H/match5/run_match5.sh $H/hybrid/$NAME 1 1000000 > /dev/null 2>&1 &
bash $H/match5/run_match5.sh $H/hybrid/$NAME 8 2000000 > /dev/null 2>&1
wait
{ echo "### $NAME  ($(date +%m-%d\ %H:%M))"; PYTHONUTF8=1 "$PY" $H/sft/tally_team6.py $NAME:$NAME; } >> $H/sft/eval_summary.txt
