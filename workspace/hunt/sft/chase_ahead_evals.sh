#!/bin/bash
# 쫓김 평가 줄 (12-03 쫓김 2 차) -- 1 차 it200, 그다음 2 차 (chase_ahead_hit) 학습이 끝나면 final · it200
H=/c/aircombat-ab/hunt/sft; cd $H
bash eval_one.sh chase_ahead it200
until [ -f $H/chase_ahead_hit/snaps/chase_ahead_hit_final.zip ]; do sleep 30; done
bash eval_one.sh chase_ahead final chase_ahead_hit
bash eval_one.sh chase_ahead it200 chase_ahead_hit
echo "== $(date +%T) 쫓김 평가 줄 끝" >> $H/eval_summary.txt
