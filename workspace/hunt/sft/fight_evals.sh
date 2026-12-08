#!/bin/bash
# 쫓김 3 차 (chase_ahead_fight) 평가 줄 -- 학습이 끝나면 final · it150 을 팀6 공식 대전 (eval_one.sh)
H=/c/aircombat-ab/hunt/sft; cd $H
until [ -f $H/chase_ahead_fight/snaps/chase_ahead_fight_final.zip ]; do sleep 30; done
bash eval_one.sh chase_ahead final chase_ahead_fight
bash eval_one.sh chase_ahead it150 chase_ahead_fight
echo "== $(date +%T) 쫓김 3 차 평가 끝" >> $H/eval_summary.txt
