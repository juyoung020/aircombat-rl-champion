#!/bin/bash
# 출발 넷 파인튜닝 (GPU 하나라 차례로) + 끝나는 대로 팀6 공식 대전 (CPU, 따로 줄) -- 12-03.
#   bash chain.sh      멈추기: sft/STOP_CHAIN (지금 도는 학습은 sft/<출발>/STOP)
#   쫓음 (chase_behind) 은 먼저 따로 띄웠다 -- 학습 줄은 그것이 끝나기 (snaps/chase_behind_final.zip) 를 기다린 뒤 나머지 셋을 차례로
H=/c/aircombat-ab/hunt/sft; cd $H
( for sp in chase_behind chase_ahead headon abeam; do
    until [ -f $H/$sp/snaps/${sp}_final.zip ] || [ -f $H/STOP_CHAIN ]; do sleep 30; done
    [ -f $H/STOP_CHAIN ] && break
    bash eval_one.sh $sp final; bash eval_one.sh $sp it100
  done ) &
until [ -f $H/chase_behind/snaps/chase_behind_final.zip ] || [ -f $H/STOP_CHAIN ]; do sleep 30; done
for sp in chase_ahead headon abeam; do
  [ -f $H/STOP_CHAIN ] && break
  [ -f $H/$sp/snaps/${sp}_final.zip ] || bash train_one.sh $sp 200
done
wait
echo "== $(date +%T) 사슬 끝" >> $H/eval_summary.txt
